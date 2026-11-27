"""Task-specific target construction, loss, and metrics."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from . import metrics
from .contracts import FieldSpec, Target
from .domain import Sample, device_state
from .physics_loss import PhysicsLossConfig, batch_residual_terms
from .task_inputs import event_quality, fault_input_view, power_flow_view

Mode = Literal["regression", "binary", "soft_probability", "sequence", "ranking"]


@dataclass(frozen=True)
class SupervisedTask:
    fields: dict[str, FieldSpec]
    modes: dict[str, Mode]

    def _validate(self, outputs, targets):
        if outputs.keys() != self.fields.keys() or targets.keys() != self.fields.keys():
            raise ValueError("outputs or targets differ from the task fields")
        for name, truth in targets.items():
            if (
                truth.values.shape != outputs[name].shape
                or truth.mask.shape != truth.values.shape
                or truth.mask.dtype != torch.bool
                or truth.values.ndim != 2
                or truth.values.size(1) != len(self.fields[name].channels)
            ):
                raise ValueError(f"invalid tensor shape or mask for {name}")
            y = truth.values[truth.mask]
            if (
                not torch.isfinite(outputs[name][truth.mask]).all()
                or not torch.isfinite(y).all()
            ):
                raise ValueError(f"nonfinite valid value in {name}")
            mode = self.modes[name]
            if mode in {"binary", "sequence"} and not ((y == 0) | (y == 1)).all():
                raise ValueError(f"expected hard binary targets in {name}")
            if mode == "soft_probability" and not ((y >= 0) & (y <= 1)).all():
                raise ValueError(f"expected probability targets in {name}")
            if mode == "ranking" and not (y >= 0).all():
                raise ValueError(f"expected nonnegative consequence targets in {name}")

    def loss(self, outputs: dict[str, Tensor], targets: dict[str, Target]) -> Tensor:
        self._validate(outputs, targets)
        losses = []
        for name, target in targets.items():
            if not target.mask.any():
                continue
            p, y = outputs[name][target.mask], target.values[target.mask]
            losses.append(
                F.binary_cross_entropy_with_logits(p, y)
                if self.modes[name] in {"binary", "sequence", "soft_probability"}
                else F.mse_loss(p, y)
            )
        if not losses:
            raise ValueError("batch has no valid supervision")
        return torch.stack(losses).mean()

    def metrics(self, outputs: dict[str, Tensor], targets: dict[str, Target]) -> dict:
        self._validate(outputs, targets)
        result = {}
        for name, target in targets.items():
            mode = self.modes[name]
            prediction = self.probability(name, outputs[name])
            evaluate = (
                metrics.binary if mode in {"binary", "sequence"} else metrics.regression
            )

            def calculate(p, y, mask):
                predicted, actual = (
                    p[mask].detach().cpu().numpy(),
                    y[mask].detach().cpu().numpy(),
                )
                report = evaluate(actual, predicted)
                if mode in {"soft_probability", "ranking"}:
                    report.update(metrics.ranking(actual, predicted))
                return report

            report = calculate(prediction, target.values, target.mask)
            if target.values.size(1) > 1:
                report["by_channel"] = {
                    label: calculate(
                        prediction[:, i], target.values[:, i], target.mask[:, i]
                    )
                    for i, label in enumerate(self.fields[name].channels)
                }
            result[name] = report
        return result

    def probability(self, field: str, output: Tensor) -> Tensor:
        if self.modes[field] in {"binary", "sequence", "soft_probability"}:
            return output.sigmoid()
        return output


@dataclass(frozen=True)
class PowerFlowTask(SupervisedTask):
    physics: PhysicsLossConfig

    @property
    def has_supervision(self):
        return self.physics.supervised > 0

    @property
    def auxiliary_weights(self):
        return {
            key: weight for key, weight in self.physics.weights.items() if weight > 0
        }

    def loss(self, outputs, targets):
        if not self.has_supervision:
            return outputs["voltage"].sum() * 0
        return self.physics.supervised * super().loss(outputs, targets)

    def auxiliary_terms(self, outputs, context):
        return (
            batch_residual_terms(outputs, context, self.auxiliary_weights)
            if self.auxiliary_weights
            else {}
        )


def task_for(
    name: str, horizon: int = 2, *, physics: PhysicsLossConfig | None = None
) -> SupervisedTask:
    if name == "power_flow":
        fields = {
            "voltage": FieldSpec("node", ("vm_pu", "va_rad")),
            "flow": FieldSpec("edge", ("pf_pu", "qf_pu", "pt_pu", "qt_pu")),
            "loading": FieldSpec("edge", ("loading_fraction",)),
        }
        modes = dict.fromkeys(fields, "regression")
        return (
            PowerFlowTask(fields, modes, physics)
            if physics is not None
            else SupervisedTask(fields, modes)
        )
    if name == "cascade":
        if horizon < 1:
            raise ValueError("cascade horizon must be positive")
        fields = {
            "events": FieldSpec(
                "edge", tuple(f"step_{i}" for i in range(1, horizon + 1))
            )
        }
        return SupervisedTask(fields, {"events": "sequence"})
    modes = {
        "fault_prediction": "binary",
        "fault_identification": "binary",
        "susceptibility": "soft_probability",
        "criticality": "ranking",
    }
    if name not in modes:
        raise ValueError(f"unknown task {name}")
    return SupervisedTask({name: FieldSpec("edge", (name,))}, {name: modes[name]})


def make_target(rows, width: int) -> Target:
    values = torch.tensor(
        [[0 if x is None else x for x in row] for row in rows], dtype=torch.float32
    ).reshape(-1, width)
    mask = torch.tensor(
        [[x is not None for x in row] for row in rows], dtype=torch.bool
    ).reshape(-1, width)
    return Target(values, mask)


def labels_for(
    sample: Sample,
    name: str,
    *,
    history: int = 2,
    horizon: int = 2,
    fault_window_seconds: float | None = None,
    allow_unlabeled: bool = False,
    fault_window_steps: int | None = None,
    window_start: int = 0,
    partial: bool = False,
    allow_unverified_events: bool = False,
) -> dict[str, Target]:
    if name == "power_flow":
        sample = power_flow_view(sample)
        if allow_unlabeled and (
            sample.snapshot is None
            or sample.snapshot.converged is None
            or (
                sample.snapshot.converged is True
                and sample.snapshot.stage not in {None, "ac_pf", "verification_pf"}
            )
        ):
            return {
                "voltage": make_target([(None, None)] * len(sample.case.buses), 2),
                "flow": make_target([(None,) * 4] * len(sample.case.branches), 4),
                "loading": make_target([(None,)] * len(sample.case.branches), 1),
            }
        return _power_flow_labels(sample)
    quality = event_quality(sample) if name in {"cascade", "fault_prediction"} else ()
    if quality and not allow_unverified_events:
        raise ValueError("unverified event labels: " + ", ".join(quality))
    if name == "cascade":
        cutoff = window_start + history - 1
        if (
            not sample.trajectory
            or window_start < 0
            or history < 1
            or horizon < 1
            or len(sample.trajectory.frames) <= cutoff + (1 if partial else horizon)
        ):
            raise ValueError("cascade needs complete history and follow-up")
        frames = sample.trajectory.frames[cutoff : cutoff + horizon + 1]
        trips = {}
        for event in sample.trajectory.events:
            if event.kind in {"branch_trip", "line_trip"}:
                trips.setdefault(event.device_id, []).append(event.time_s)
        rows = []
        for branch in sample.case.branches:
            row = []
            eligible = device_state(
                branch, sample.condition.states | frames[0].states
            ).in_service
            for left, right in zip(frames, frames[1:]):
                online = (
                    eligible
                    and device_state(
                        branch, sample.condition.states | left.states
                    ).in_service
                )
                hit = any(
                    left.time_s < event <= right.time_s
                    for event in trips.get(branch.id, ())
                )
                row.append(float(hit) if online and (hit or not quality) else None)
            rows.append(row + [None] * (horizon - len(row)))
        return {"events": make_target(rows, horizon)}
    task_for(name, horizon)
    source = sample.labels.get(name)
    fixture = sample.origin.source.startswith("gridml:synthetic-offline-fixture:")
    if source is not None and not fixture:
        protocol = sample.label_protocols.get(name)
        if name == "fault_identification" and (
            protocol is None
            or any(
                measurement.source == protocol.source
                for measurement in sample.measurements.records
            )
        ):
            raise ValueError(
                "fault identification labels need an independent reference protocol"
            )
        if name == "susceptibility" and (
            not protocol or not protocol.distribution or not protocol.denominator
        ):
            raise ValueError(
                "susceptibility labels need a disturbance distribution and a positive denominator"
            )
        if name == "criticality" and (not protocol or not protocol.consequence):
            raise ValueError(
                "criticality labels need a conditional consequence and protocol"
            )
        if (
            name == "criticality"
            and sample.simulation
            and not sample.simulation.terminal_available
        ):
            raise ValueError("conditional terminal consequence is unavailable")
    if (
        name == "fault_prediction"
        and fault_window_steps is not None
        and (
            isinstance(fault_window_steps, bool)
            or not isinstance(fault_window_steps, int)
            or fault_window_steps <= 0
        )
    ):
        raise ValueError("fault window steps must be a positive integer")
    if (
        name == "fault_prediction"
        and fault_window_steps is not None
        and fault_window_seconds is not None
    ):
        raise ValueError("choose one fault time axis")
    width = fault_window_seconds if fault_window_steps is None else fault_window_steps
    axis = "seconds" if fault_window_steps is None else "journal_step"
    if name == "fault_prediction" and source is not None and not fixture:
        protocol = sample.label_protocols.get(name)
        if (
            protocol is None
            or protocol.time_axis is None
            or (
                width is not None
                and (protocol.time_axis != axis or protocol.window != width)
            )
        ):
            raise ValueError(
                "precomputed fault labels need a matching window and time-axis protocol"
            )
    if (
        name == "fault_prediction"
        and sample.trajectory
        and width is not None
        and sample.trajectory.time_axis != axis
    ):
        raise ValueError("fault window time axis does not match the trajectory")
    if name == "fault_prediction" and source is None and width is not None:
        start = sample.condition.time_s
        end = start + width
        trajectory = sample.trajectory
        if (
            width <= 0
            or trajectory is None
            or (axis == "journal_step" and start != int(start))
            or trajectory.frames[0].time_s > start
            or trajectory.frames[-1].time_s < end
        ):
            raise ValueError(
                "fault labels need complete outcome observation through the declared window"
            )
        trips = {
            event.device_id
            for event in trajectory.events
            if event.kind in {"branch_trip", "line_trip"}
            and start < event.time_s <= end
        }
        states = fault_input_view(sample).condition.states
        source = {
            branch.id: float(branch.id in trips)
            if branch.id in trips or not quality
            else None
            for branch in sample.case.branches
            if device_state(branch, states).in_service
        }
    if source is None:
        raise ValueError(f"sample {sample.id} has no {name} labels")
    if quality:
        source = {key: value if value == 1 else None for key, value in source.items()}
    if set(source) - {branch.id for branch in sample.case.branches}:
        raise ValueError(f"unknown branch in {name} label")
    values = (value for value in source.values() if value is not None)
    if name in {"fault_prediction", "fault_identification"} and any(
        v not in {0, 1} for v in values
    ):
        raise ValueError(f"{name} labels must be binary")
    if name == "susceptibility" and any(not 0 <= v <= 1 for v in values):
        raise ValueError("susceptibility labels must be probabilities")
    if name == "criticality" and any(v < 0 for v in values):
        raise ValueError("criticality labels must be nonnegative")
    return {
        name: make_target(
            [[source.get(branch.id)] for branch in sample.case.branches], 1
        )
    }


def _power_flow_labels(sample: Sample) -> dict[str, Target]:
    snapshot = sample.snapshot
    if (
        snapshot is None
        or snapshot.converged is not True
        or snapshot.stage not in {None, "ac_pf", "verification_pf"}
    ):
        raise ValueError("AC PF labels require a converged reference snapshot")
    buses, flows, loads = [], [], []
    states = sample.condition.states | snapshot.states
    for bus in sample.case.buses:
        row = snapshot.buses.get(bus.id)
        live = device_state(bus, states).in_service
        buses.append((row.vm_pu, row.va_rad) if row and live else (None, None))
    scale = sample.case.base_mva
    for branch in sample.case.branches:
        flow = snapshot.branches.get(branch.id)
        if flow is None or not device_state(branch, states).in_service:
            flows.append((None,) * 4)
            loads.append((None,))
        else:
            ends = flow.from_end, flow.to_end
            flows.append(
                tuple(
                    value / scale if value is not None else None
                    for end in ends
                    for value in (end.p_mw, end.q_mvar)
                )
            )
            loads.append(
                (flow.loading_fraction if branch.rate_mva is not None else None,)
            )
    return {
        "voltage": make_target(buses, 2),
        "flow": make_target(flows, 4),
        "loading": make_target(loads, 1),
    }

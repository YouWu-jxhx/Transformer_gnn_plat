"""Task-specific target construction, loss, and metrics."""

import math
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Literal

import torch
from pydantic import Field
from torch import Tensor
from torch.nn import functional as F

from . import metrics
from .contracts import FieldSpec, Target
from .domain import Record, Sample, device_state
from .pf_stages import pf_fingerprint
from .physics_loss import PhysicsLossConfig, batch_residual_terms
from .risk import BranchExposure, coordinate_end
from .task_inputs import (
    event_quality,
    fault_input_view,
    fixed_pf_modes,
    has_controlled_protocol,
    power_flow_view,
)

PF_TARGET_CONTRACT = "fixed_controls_physical_pf_v4"
FAULT_TARGET_CONTRACT = "contingency_solved_controls_v5"

Mode = Literal["regression", "binary", "soft_probability", "sequence", "ranking"]


@dataclass(frozen=True)
class SupervisedTask:
    fields: dict[str, FieldSpec]
    modes: dict[str, Mode]
    pos_weight: float = dc_field(default=1.0, kw_only=True)
    focal_gamma: float = dc_field(default=0.0, kw_only=True)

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
            if truth.weight is not None and (
                truth.weight.shape != truth.values.shape
                or not torch.isfinite(truth.weight[truth.mask]).all()
                or not (truth.weight[truth.mask] > 0).all()
            ):
                raise ValueError(f"invalid supervision weights in {name}")

    def loss(self, outputs: dict[str, Tensor], targets: dict[str, Target]) -> Tensor:
        self._validate(outputs, targets)
        losses = []
        for name, target in targets.items():
            if not target.mask.any():
                continue
            p, y = outputs[name][target.mask], target.values[target.mask]
            mode = self.modes[name]
            if mode in {"binary", "sequence", "soft_probability"}:
                ce = F.binary_cross_entropy_with_logits(p, y, reduction="none")
                if mode != "soft_probability":
                    focal = (
                        (-torch.expm1(-ce)).pow(self.focal_gamma)
                        if self.focal_gamma
                        else 1.0
                    )
                    ce = ce * focal * torch.where(y == 1, self.pos_weight, 1.0)
                if target.weight is not None:
                    weight = target.weight[target.mask]
                    losses.append((ce * weight).sum() / weight.sum())
                else:
                    losses.append(ce.mean())
            else:
                losses.append(F.mse_loss(p, y))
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
                if mode == "soft_probability":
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
            if mode == "soft_probability" and target.weight is not None:
                valid = target.mask
                weights = target.weight[valid].detach().cpu().numpy()
                report["exposure_weighted_regression"] = metrics.regression(
                    target.values[valid].detach().cpu().numpy(),
                    prediction[valid].detach().cpu().numpy(),
                    weights=weights,
                )
                report["exposure_weight_sum"] = float(weights.sum())
            result[name] = report
        return result

    def probability(self, field: str, output: Tensor) -> Tensor:
        if self.modes[field] in {"binary", "sequence", "soft_probability"}:
            return output.sigmoid()
        return output


class PFObjective(Record):
    generators: bool = False
    channel_weights: dict[str, float] = Field(default_factory=dict)


def fit_pf_scales(batches, fields):
    rows = {key: [[] for _ in spec.channels] for key, spec in fields.items()}
    for batch in batches:
        for key, target in batch.targets.items():
            for j, parts in enumerate(rows[key]):
                parts.append(target.values[:, j][target.mask[:, j]].double())
    scales = {}
    for key, groups in rows.items():
        for j, parts in enumerate(groups):
            values = torch.cat(parts) if parts else torch.empty(0)
            if values.numel() < 2:
                deviation = 1.0
            elif key == "voltage" and j == 1:
                center = torch.atan2(values.sin().mean(), values.cos().mean())
                angle = values - center
                deviation = float(
                    torch.atan2(angle.sin(), angle.cos()).square().mean().sqrt()
                )
            else:
                deviation = float(values.std(unbiased=False))
            scales[f"{key}.{fields[key].channels[j]}"] = (
                deviation if deviation >= 1e-6 else 1.0
            )
    return scales


@dataclass(frozen=True)
class PowerFlowTask(SupervisedTask):
    physics: PhysicsLossConfig
    objective: PFObjective | None = None
    scales: dict[str, float] | None = None
    legacy_outputs: bool = False

    def decode(self, outputs, graph):
        if self.legacy_outputs and self.objective is None:
            return outputs
        vm, va = outputs["voltage"].unbind(dim=1)
        volts = torch.stack(
            (F.softplus(vm) + 1e-6, torch.atan2(va.sin(), va.cos())), dim=1
        )
        flow = outputs["flow"]
        ends = torch.linalg.vector_norm(flow.reshape(-1, 2, 2), dim=2).max(dim=1).values
        denom = torch.where(graph.rate_known, graph.rate_pu, 1)
        loading = torch.where(graph.rate_known, ends / denom, 0)
        return {**outputs, "voltage": volts, "loading": loading[:, None]}

    def channel_losses(self, outputs, targets):
        losses = {}
        for field, spec in self.fields.items():
            target = targets[field]
            for j, channel in enumerate(spec.channels):
                valid = target.mask[:, j]
                key = f"{field}.{channel}"
                error = outputs[field][valid, j] - target.values[valid, j]
                if field == "voltage" and channel == "va_rad":
                    error = torch.atan2(error.sin(), error.cos())
                losses[key] = (
                    (error / (self.scales or {}).get(key, 1.0)).square().mean()
                    if error.numel()
                    else None
                )
        return losses

    def metrics(self, outputs, targets):
        target = targets["voltage"]
        estimate = outputs["voltage"]
        delta = estimate[:, 1] - target.values[:, 1]
        wrapped = torch.atan2(delta.sin(), delta.cos())
        aligned = torch.stack((estimate[:, 0], target.values[:, 1] + wrapped), dim=1)
        result = super().metrics({**outputs, "voltage": aligned}, targets)
        actual = wrapped[target.mask[:, 1]].detach().cpu().numpy()
        periodic = metrics.regression(actual * 0, actual)
        result["voltage"]["by_channel"]["va_rad"] = periodic
        return result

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
        self._validate(outputs, targets)
        weights = self.objective.channel_weights if self.objective else {}
        terms = self.channel_losses(outputs, targets)
        weighted = [
            (value, weights.get(key, 1.0))
            for key, value in terms.items()
            if value is not None and weights.get(key, 1.0) > 0
        ]
        if not weighted:
            raise ValueError("batch has no positively weighted PF supervision")
        return (
            self.physics.supervised
            * sum(value * weight for value, weight in weighted)
            / sum(weight for _, weight in weighted)
        )

    def auxiliary_terms(self, outputs, context):
        return (
            batch_residual_terms(outputs, context, self.auxiliary_weights)
            if self.auxiliary_weights
            else {}
        )


def task_for(
    name: str,
    horizon: int = 2,
    *,
    physics: PhysicsLossConfig | None = None,
    pf_objective: PFObjective | None = None,
    scales=None,
    pos_weight: float = 1.0,
    focal_gamma: float = 0.0,
    legacy_pf_outputs: bool = False,
) -> SupervisedTask:
    if (
        not math.isfinite(pos_weight)
        or pos_weight <= 0
        or not math.isfinite(focal_gamma)
        or focal_gamma < 0
    ):
        raise ValueError("invalid binary loss weights")
    if name == "power_flow":
        fields = {
            "voltage": FieldSpec("node", ("vm_pu", "va_rad")),
            "flow": FieldSpec("edge", ("pf_pu", "qf_pu", "pt_pu", "qt_pu")),
            "loading": FieldSpec("edge", ("loading_fraction",)),
        }
        if pf_objective and pf_objective.generators:
            fields["generation"] = FieldSpec("generator", ("pg_pu", "qg_pu"))
        modes = dict.fromkeys(fields, "regression")
        if pf_objective:
            known = {
                f"{key}.{channel}"
                for key, spec in fields.items()
                for channel in spec.channels
            }
            if any(
                k not in known or v < 0 for k, v in pf_objective.channel_weights.items()
            ):
                raise ValueError("invalid PF channel weight")
        return PowerFlowTask(
            fields,
            modes,
            physics or PhysicsLossConfig(),
            pf_objective,
            scales,
            legacy_pf_outputs,
        )
    if name == "cascade":
        if horizon < 1:
            raise ValueError("cascade horizon must be positive")
        fields = {
            "events": FieldSpec(
                "edge", tuple(f"step_{i}" for i in range(1, horizon + 1))
            )
        }
        return SupervisedTask(
            fields,
            {"events": "sequence"},
            pos_weight=pos_weight,
            focal_gamma=focal_gamma,
        )
    modes = {
        "fault_prediction": "binary",
        "fault_identification": "binary",
        "susceptibility": "soft_probability",
        "criticality": "ranking",
    }
    if name not in modes:
        raise ValueError(f"unknown task {name}")
    return SupervisedTask(
        {name: FieldSpec("edge", (name,))},
        {name: modes[name]},
        pos_weight=pos_weight,
        focal_gamma=focal_gamma,
    )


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
    fault_context: Literal[
        "as_recorded", "pre_contingency", "post_contingency"
    ] = "as_recorded",
    fault_post_input: Literal["topology", "solved"] = "topology",
    window_start: int = 0,
    partial: bool = False,
    allow_unverified_events: bool = False,
    generator_targets: bool = False,
    derive_loading: bool = False,
    risk: BranchExposure | None = None,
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
                **(
                    {
                        "generation": make_target(
                            [(None, None)] * len(sample.case.generators), 2
                        )
                    }
                    if generator_targets
                    else {}
                ),
            }
        targets = _power_flow_labels(sample, derive_loading=derive_loading)
        if generator_targets:
            snapshot = sample.snapshot
            states = sample.condition.states | snapshot.states
            rows = []
            for gen in sample.case.generators:
                power = (
                    snapshot.generators.get(gen.id)
                    if device_state(gen, states).in_service
                    else None
                )
                rows.append(
                    tuple(
                        v / sample.case.base_mva if v is not None else None
                        for v in (power.p_mw, power.q_mvar)
                    )
                    if power
                    else (None, None)
                )
            targets["generation"] = make_target(rows, 2)
        return targets
    if name in {"cascade", "fault_prediction"} and has_controlled_protocol(sample):
        raise ValueError("controlled trials require a separate consequence protocol")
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
        risk = risk or BranchExposure(sample)
        times = risk.times[cutoff : cutoff + horizon + 1]
        rows = []
        for branch in sample.case.branches:
            row = (
                [
                    risk.label(branch, left, right, complete_ledger=not quality)
                    for left, right in zip(times, times[1:])
                ]
                if risk.observed_online(branch, cutoff)
                else []
            )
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
        if name == "susceptibility" and (not protocol or not protocol.distribution):
            raise ValueError(
                "susceptibility labels need a documented disturbance distribution"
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
    if (
        name == "fault_prediction"
        and fault_context != "as_recorded"
        and not sample.trajectory
        and sample.groups.get("fault_context") != fault_context
    ):
        raise ValueError(
            "explicit contingency context needs a recorded cutoff or an attested operating input"
        )
    if name == "fault_prediction" and source is not None and not fixture:
        protocol = sample.label_protocols.get(name)
        if (
            protocol is None
            or protocol.time_axis is None
            or (
                fault_context != "as_recorded"
                and protocol.fault_context != fault_context
            )
            or (
                width is not None
                and (protocol.time_axis != axis or protocol.window != width)
            )
        ):
            raise ValueError(
                "precomputed fault labels need a matching window and time-axis protocol"
            )
        if width is None:
            width, axis = protocol.window, protocol.time_axis
    if name == "fault_prediction" and fixture and width is None and source is not None:
        width = 2.0
    if (
        name == "fault_prediction"
        and sample.trajectory
        and width is not None
        and sample.trajectory.time_axis != axis
    ):
        raise ValueError("fault window time axis does not match the trajectory")
    if name == "fault_prediction" and width is not None:
        asserted = source if not fixture else None
        if asserted is not None and set(asserted) - {
            edge.id for edge in sample.case.branches
        }:
            raise ValueError("unknown branch in fault_prediction label")
        observed_input = fault_input_view(
            sample, fault_context, post_input=fault_post_input
        )
        start = observed_input.condition.time_s
        end = coordinate_end(start, width, axis)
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
        risk = risk or BranchExposure(sample)
        excluded = (
            set(sample.initial_fault.device_ids)
            if fault_context == "pre_contingency" and sample.initial_fault
            else set()
        )
        source = {
            branch.id: risk.label(branch, start, end, complete_ledger=not quality)
            for branch in sample.case.branches
            if branch.id not in excluded
        }
        if asserted is not None:
            if any(
                value is not None
                and source.get(key) is not None
                and value != source[key]
                for key, value in asserted.items()
            ):
                raise ValueError(
                    "precomputed fault label disagrees with recorded event or exposure"
                )
            source = {
                key: source.get(key) if value is not None else None
                for key, value in asserted.items()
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
    if name == "criticality":
        identity = pf_fingerprint(sample.case, sample.condition)
        protocol = sample.label_protocols.get(name)
        for key, value in source.items():
            if value is None:
                continue
            evidence = sample.criticality_pairs.get(key)
            if (
                evidence is None
                or not evidence.pre_history_sha256
                or evidence.condition_fingerprint != identity
                or evidence.baseline_id == evidence.intervention_id
                or evidence.outage_confirmed_at is None
                or evidence.outage_confirmed_at < evidence.intervention_offset
                or (
                    protocol
                    and protocol.window is not None
                    and evidence.outage_confirmed_at > protocol.window
                )
                or value != evidence.intervention_outcome - evidence.baseline_outcome
            ):
                raise ValueError(
                    "all criticality labels need verified matched intervention evidence"
                )
    result = make_target(
        [[source.get(branch.id)] for branch in sample.case.branches], 1
    )
    if name == "susceptibility":
        protocol = sample.label_protocols.get(name)
        uniform = (
            protocol.denominator
            if protocol and protocol.denominator_scope == "uniform"
            else None
        )
        weights = []
        for branch in sample.case.branches:
            if source.get(branch.id) is None:
                weights.append(0)
                continue
            estimate = sample.exposure_estimates.get(branch.id)
            if estimate is not None:
                if uniform is not None and estimate.trials != uniform:
                    raise ValueError(
                        f"conflicting uniform exposure denominator for {branch.id}"
                    )
                weights.append(estimate.trials)
            elif uniform is not None:
                weights.append(uniform)
            else:
                raise ValueError(
                    f"missing exposure denominator for {branch.id}; provide a branch estimate or declare verified uniform exposure"
                )
        result = Target(
            result.values,
            result.mask,
            torch.tensor(weights, dtype=torch.float32).reshape(-1, 1),
        )
    return {name: result}


def _power_flow_labels(sample: Sample, *, derive_loading=False) -> dict[str, Target]:
    snapshot = sample.snapshot
    if (
        snapshot is None
        or snapshot.converged is not True
        or snapshot.stage not in {None, "ac_pf", "verification_pf"}
    ):
        raise ValueError("AC PF labels require a converged reference snapshot")
    if not fixed_pf_modes(sample.case, snapshot, sample.condition.states):
        raise ValueError(
            "unsupported PF bus mode transition (including PV/PQ or Slack)"
        )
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
            loading = flow.loading_fraction if branch.rate_mva is not None else None
            if derive_loading:
                physical = [value for end in ends for value in (end.p_mw, end.q_mvar)]
                loading = (
                    max(math.hypot(*physical[:2]), math.hypot(*physical[2:]))
                    / branch.rate_mva
                    if branch.rate_mva is not None
                    and all(v is not None for v in physical)
                    else None
                )
            loads.append((loading,))
    return {
        "voltage": make_target(buses, 2),
        "flow": make_target(flows, 4),
        "loading": make_target(loads, 1),
    }

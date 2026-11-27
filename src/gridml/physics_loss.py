"""Differentiable AC residuals on unscaled positive-sequence case data."""

from collections import defaultdict
from dataclasses import dataclass, fields
from typing import Literal

import torch
from pydantic import Field, model_validator
from torch import Tensor

from .domain import Record, Sample, device_state
from .physics import branch_admittance

Term = Literal[
    "active_balance",
    "reactive_balance",
    "terminal_flow",
    "voltage_bounds",
    "generator_p_bounds",
    "generator_q_bounds",
    "thermal_bounds",
    "loading",
    "voltage_setpoint",
    "reference_angle",
]


class PhysicsLossConfig(Record):
    supervised: float = Field(default=1, ge=0)
    weights: dict[Term, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_weights(self):
        if any(weight < 0 for weight in self.weights.values()):
            raise ValueError("physics weights must be nonnegative")
        if not (self.supervised or any(self.weights.values())):
            raise ValueError("enable supervision or at least one physics term")
        return self


@dataclass(frozen=True)
class ACCaseInput:
    node_active: Tensor
    edge_active: Tensor
    branch_index: Tensor
    admittance: Tensor
    shunt: Tensor
    pq: Tensor
    voltage_bounds: Tensor
    setpoints: Tensor
    rating: Tensor
    load: Tensor
    generator_bounds: Tensor

    def to(self, device):
        return ACCaseInput(
            *(getattr(self, field.name).to(device) for field in fields(self))
        )


def ac_case_input(sample: Sample) -> ACCaseInput:
    case, condition = sample.case, sample.condition
    if sample.snapshot is not None and sample.snapshot.converged is False:
        raise ValueError("exclude known nonconverged cases from physics loss")
    states = condition.states
    base = case.base_mva
    node_map = {bus.id: i for i, bus in enumerate(case.buses)}
    node_active = [device_state(bus, states).in_service for bus in case.buses]
    terminal = [(node_map[e.from_bus], node_map[e.to_bus]) for e in case.branches]
    edge_active = [device_state(edge, states).in_service for edge in case.branches]
    if any(
        enabled and not (node_active[f] and node_active[t])
        for enabled, (f, t) in zip(edge_active, terminal, strict=True)
    ):
        raise ValueError("online branch connected to an unavailable terminal")
    shunt = [0j] * len(case.buses)
    for item in case.shunts:
        if device_state(item, states).in_service:
            node = node_map[item.bus]
            if not node_active[node]:
                raise ValueError("online shunt connected to an unavailable terminal")
            shunt[node] += complex(item.g_pu, -item.b_pu)
    load = defaultdict(list)
    generators = defaultdict(list)
    for item in case.loads:
        if device_state(item, states).in_service:
            value = condition.load.get(item.id, item)
            load[item.bus].append((value.p_mw, value.q_mvar))
    for item in case.generators:
        if device_state(item, states).in_service:
            generators[item.bus].append(
                (item.pmin_mw, item.pmax_mw, item.qmin_mvar, item.qmax_mvar)
            )

    pq, v_bounds, setpoints, demand, g_bounds = [], [], [], [], []
    inf = float("nan")

    def optional(value, scale=1):
        return value / scale if value is not None else inf

    for bus in case.buses:
        schedule = condition.buses.get(bus.id)
        v_bounds.append((bus.vmin_pu, bus.vmax_pu))
        pq.append(
            (
                optional(schedule.p_mw, base)
                if schedule and bus.kind in {"PV", "PQ"}
                else inf,
                optional(schedule.q_mvar, base)
                if schedule and bus.kind == "PQ"
                else inf,
            )
        )
        # VR and angle are meaningful where voltage magnitude and reference are prescribed.
        setpoints.append(
            (
                optional(schedule.vm_set_pu)
                if schedule and bus.kind in {"PV", "Slack"}
                else inf,
                (
                    schedule.va_set_rad
                    if schedule and schedule.va_set_rad is not None
                    else bus.reference_rad
                )
                if bus.kind == "Slack"
                else inf,
            )
        )
        demand.append(
            tuple(
                sum(column) / base if all(v is not None for v in column) else inf
                for column in zip(*load[bus.id], strict=True)
            )
            if load[bus.id]
            else (inf, inf)
        )
        g_bounds.append(
            tuple(
                sum(column) / base if all(v is not None for v in column) else inf
                for column in zip(*generators[bus.id], strict=True)
            )
            if generators[bus.id]
            else (inf, inf, inf, inf)
        )

    return ACCaseInput(
        torch.tensor(node_active, dtype=torch.bool),
        torch.tensor(edge_active, dtype=torch.bool),
        torch.tensor(terminal, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        torch.tensor(
            [branch_admittance(e) for e in case.branches], dtype=torch.complex128
        ).reshape(-1, 4),
        torch.tensor(shunt, dtype=torch.complex128),
        torch.tensor(pq, dtype=torch.float64),
        torch.tensor(v_bounds, dtype=torch.float64),
        torch.tensor(setpoints, dtype=torch.float64),
        torch.tensor(
            [optional(edge.rate_mva, base) for edge in case.branches],
            dtype=torch.float64,
        ),
        torch.tensor(demand, dtype=torch.float64),
        torch.tensor(g_bounds, dtype=torch.float64),
    )


def ac_residuals(
    case: ACCaseInput, voltage: Tensor, flow: Tensor, loading: Tensor
) -> dict[str, Tensor]:
    """Return residual vectors in p.u., radians or loading fraction, masked before arithmetic."""
    vm, va = voltage.double().unbind(dim=1)
    active, online = case.node_active, case.edge_active
    v = torch.complex(vm * va.cos(), vm * va.sin())
    i, j = case.branch_index[:, online]
    yff, yft, ytf, ytt = case.admittance[online].unbind(dim=1)
    vf, vt = v[i], v[j]
    sf = vf * (yff * vf + yft * vt).conj()
    st = vt * (ytf * vf + ytt * vt).conj()
    # Reduce real/imaginary components separately for portability with autograd and CUDA.
    terminal = torch.stack((sf.real, sf.imag, st.real, st.imag), dim=1)
    shunt = v.abs().square() * case.shunt
    injected = torch.stack((shunt.real, shunt.imag), dim=1).index_add(
        0, i, terminal[:, :2]
    )
    injected = injected.index_add(0, j, terminal[:, 2:])
    rated = case.rating[online]
    has_rate = rated.isfinite()
    loading_calc = torch.maximum(sf.abs(), st.abs())[has_rate] / rated[has_rate]

    def balance(channel):
        reference = case.pq[:, channel]
        mask = active & reference.isfinite()
        return injected[mask, channel] - reference[mask]

    def limits(value, bound):
        low, high = bound.unbind(dim=1)
        return (low - value).relu() + (value - high).relu()

    def generator(channel):
        bounds = case.generator_bounds[:, 2 * channel : 2 * channel + 2]
        pd = case.load[:, channel]
        mask = active & bounds.isfinite().all(dim=1) & pd.isfinite()
        return limits(injected[mask, channel] + pd[mask], bounds[mask])

    specified = active & case.setpoints[:, 0].isfinite()
    slack = active & case.setpoints[:, 1].isfinite()
    angle = va[slack] - case.setpoints[slack, 1]
    return {
        "active_balance": balance(0),
        "reactive_balance": balance(1),
        "terminal_flow": (flow[online].double() - terminal).flatten(),
        "voltage_bounds": limits(vm[active], case.voltage_bounds[active]),
        "generator_p_bounds": generator(0),
        "generator_q_bounds": generator(1),
        "thermal_bounds": (loading_calc - 1).relu(),
        "loading": loading[online, 0][has_rate] - loading_calc,
        "voltage_setpoint": vm[specified] - case.setpoints[specified, 0],
        "reference_angle": torch.atan2(angle.sin(), angle.cos()),
    }


def batch_residual_terms(outputs, cases, weights):
    if not cases:
        raise ValueError("missing AC case inputs for the physics objective")
    terms = defaultdict(list)
    n = e = 0
    for case in cases:
        nb, ne = len(case.node_active), len(case.edge_active)
        residuals = ac_residuals(
            case,
            outputs["voltage"][n : n + nb],
            outputs["flow"][e : e + ne],
            outputs["loading"][e : e + ne],
        )
        for key, value in residuals.items():
            if weights.get(key, 0):
                terms[key].append((value.square().sum(), value.numel()))
        n, e = n + nb, e + ne
    if (
        n != len(outputs["voltage"])
        or e != len(outputs["flow"])
        or e != len(outputs["loading"])
    ):
        raise ValueError("AC outputs are misaligned with the case inputs")
    return {
        key: (torch.stack([v for v, _ in values]).sum(), sum(n for _, n in values))
        for key, values in terms.items()
    }

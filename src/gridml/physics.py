"""Independent checks on positive-sequence AC states."""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

from .domain import GridCase, GridSnapshot, OperatingCondition, device_state
from .operating import resolve_operating


@dataclass(frozen=True)
class Check:
    name: str
    maximum_error: float | None
    threshold: float
    passed: bool | None
    count: int
    reason: str | None = None


@dataclass(frozen=True)
class ACState:
    injection_mva: dict[str, complex]
    terminal_mva: dict[str, tuple[complex, complex]]


class Solver(Protocol):
    def solve(self, case: GridCase, condition: OperatingCondition) -> GridSnapshot: ...


def branch_admittance(branch) -> tuple[complex, complex, complex, complex]:
    """From/to pi-model coefficients in the canonical tap convention."""
    y = 1 / complex(branch.r_pu, branch.x_pu)
    half = y + complex(0, branch.b_pu / 2)
    tap = branch.tap * complex(math.cos(branch.shift_rad), math.sin(branch.shift_rad))
    return half / abs(tap) ** 2, -y / tap.conjugate(), -y / tap, half


def ac_quantities(case, voltage: dict[str, complex], states=None) -> ACState:
    states = states or {}
    active = {bus.id for bus in case.buses if device_state(bus, states).in_service}
    if set(voltage) != active or any(
        abs(v) <= 0 or not math.isfinite(abs(v)) for v in voltage.values()
    ):
        raise ValueError("valid voltage is required at each and only active bus")
    injected = dict.fromkeys(active, 0j)
    flows = {}
    for branch in case.branches:
        if not device_state(branch, states).in_service:
            continue
        f, t = branch.from_bus, branch.to_bus
        if f not in active or t not in active:
            raise ValueError(f"active branch {branch.id} has unavailable terminal")
        yff, yft, ytf, ytt = branch_admittance(branch)
        vf, vt = voltage[f], voltage[t]
        current_f = yff * vf + yft * vt
        current_t = ytf * vf + ytt * vt
        sf = case.base_mva * vf * current_f.conjugate()
        st = case.base_mva * vt * current_t.conjugate()
        flows[branch.id] = sf, st
        injected[f] += sf
        injected[t] += st
    for shunt in case.shunts:
        if device_state(shunt, states).in_service:
            if shunt.bus not in active:
                raise ValueError(f"active shunt {shunt.id} has unavailable terminal")
            injected[shunt.bus] += (
                abs(voltage[shunt.bus]) ** 2
                * case.base_mva
                * complex(shunt.g_pu, -shunt.b_pu)
            )
    return ACState(injected, flows)


def _check(name, errors, threshold, reason="tolerance exceeded"):
    error = max(errors, default=None)
    return Check(
        name,
        error,
        threshold,
        None if error is None else error <= threshold,
        len(errors),
        "no comparable data"
        if error is None
        else reason
        if error > threshold
        else None,
    )


def _topology(case, states, snapshot):
    active = {b.id for b in case.buses if device_state(b, states).in_service}
    adjacency = defaultdict(set)
    for branch in case.branches:
        if device_state(branch, states).in_service:
            if not {branch.from_bus, branch.to_bus} <= active:
                raise ValueError(f"active branch {branch.id} has unavailable terminal")
            adjacency[branch.from_bus].add(branch.to_bus)
            adjacency[branch.to_bus].add(branch.from_bus)
    slack = {
        bus.id
        for bus in case.buses
        if (
            snapshot.buses[bus.id].effective_kind or bus.kind
            if bus.id in snapshot.buses
            else bus.kind
        )
        == "Slack"
    }
    pending = set(active)
    islands = []
    while pending:
        component = set()
        stack = [next(iter(pending))]
        while stack:
            node = stack.pop()
            if node not in component:
                component.add(node)
                stack.extend(adjacency[node] - component)
        pending -= component
        islands.append(abs(len(component & slack) - 1))
    return active, active & slack, islands


def validate_ac(
    case: GridCase,
    condition: OperatingCondition,
    snapshot: GridSnapshot,
    *,
    power_tolerance: float = 1e-4,
    voltage_tolerance: float = 1e-6,
    angle_tolerance: float = 1e-6,
) -> tuple[Check, ...]:
    if any(
        not math.isfinite(x) or x < 0
        for x in (power_tolerance, voltage_tolerance, angle_tolerance)
    ):
        raise ValueError("tolerances must be finite and nonnegative")
    if snapshot.converged is False:
        return (
            Check(
                "snapshot_convergence", 1, 0, False, 1, "source reported nonconvergence"
            ),
        )
    states = condition.states | snapshot.states
    schedule = resolve_operating(
        case, condition.model_copy(update={"states": states})
    ).buses
    try:
        active, slack, islands = _topology(case, states, snapshot)
        missing = active - {
            bid
            for bid, point in snapshot.buses.items()
            if point.vm_pu is not None and point.va_rad is not None
        }
        if missing:
            raise ValueError(f"missing voltage at active buses {sorted(missing)}")
        voltage = {
            bid: snapshot.buses[bid].vm_pu
            * complex(
                math.cos(snapshot.buses[bid].va_rad),
                math.sin(snapshot.buses[bid].va_rad),
            )
            for bid in active
        }
        quantities = ac_quantities(case, voltage, states)
    except ValueError as error:
        return (Check("ac_inputs", 1, 0, False, 1, str(error)),)
    angle_errors, voltage_errors, voltage_setpoint_errors = [], [], []
    p_errors, q_errors, flow_errors, overloads, loading_errors = [], [], [], [], []
    for bus in case.buses:
        if bus.id not in active:
            continue
        actual = snapshot.buses[bus.id]
        setpoint = schedule[bus.id]
        p = (
            actual.p_mw
            if actual.p_mw is not None
            else (setpoint.p_mw if setpoint else None)
        )
        q = (
            actual.q_mvar
            if actual.q_mvar is not None
            else (setpoint.q_mvar if setpoint else None)
        )
        calculated = quantities.injection_mva[bus.id]
        voltage_errors.append(
            max(0, bus.vmin_pu - actual.vm_pu, actual.vm_pu - bus.vmax_pu)
        )
        if bus.id in slack:
            reference = (
                setpoint.va_set_rad
                if setpoint and setpoint.va_set_rad is not None
                else bus.reference_rad
            )
            angle_errors.append(
                abs(math.remainder(actual.va_rad - reference, 2 * math.pi))
            )
        if (
            setpoint
            and setpoint.vm_set_pu is not None
            and (actual.effective_kind or bus.kind) in {"PV", "Slack"}
        ):
            voltage_setpoint_errors.append(abs(actual.vm_pu - setpoint.vm_set_pu))
        if p is not None:
            p_errors.append(abs(p - calculated.real))
        if q is not None:
            q_errors.append(abs(q - calculated.imag))
    for branch in case.branches:
        flow = snapshot.branches.get(branch.id)
        expected = quantities.terminal_mva.get(branch.id, (0j, 0j))
        if flow:
            for terminal, calculated in zip(
                (flow.from_end, flow.to_end), expected, strict=True
            ):
                if terminal.p_mw is not None:
                    flow_errors.append(abs(terminal.p_mw - calculated.real))
                if terminal.q_mvar is not None:
                    flow_errors.append(abs(terminal.q_mvar - calculated.imag))
        if branch.id in quantities.terminal_mva and branch.rate_mva is not None:
            demand = max(map(abs, expected))
            overloads.append(max(0, demand - branch.rate_mva))
            if flow and flow.loading_fraction is not None:
                loading_errors.append(
                    abs(flow.loading_fraction - demand / branch.rate_mva)
                )
    generator_errors = []
    for device in case.generators:
        if not device_state(device, states).in_service:
            continue
        power = snapshot.generators.get(device.id)
        if power is None:
            continue
        for value, low, high in (
            (power.p_mw, device.pmin_mw, device.pmax_mw),
            (power.q_mvar, device.qmin_mvar, device.qmax_mvar),
        ):
            if value is not None and (low is not None or high is not None):
                generator_errors.append(
                    max(
                        0,
                        low - value if low is not None else 0,
                        value - high if high is not None else 0,
                    )
                )
    return (
        _check(
            "island_reference_count",
            islands,
            0,
            "each active island requires one reference",
        ),
        _check("reference_angle_rad", angle_errors, angle_tolerance),
        _check("voltage_limits_pu", voltage_errors, voltage_tolerance),
        _check("voltage_setpoint_pu", voltage_setpoint_errors, voltage_tolerance),
        _check("active_injection_mw", p_errors, power_tolerance),
        _check("reactive_injection_mvar", q_errors, power_tolerance),
        _check("terminal_flow_mw_mvar", flow_errors, power_tolerance),
        _check("thermal_excess_mva", overloads, power_tolerance),
        _check("loading_fraction", loading_errors, voltage_tolerance),
        _check("generator_limits_mw_mvar", generator_errors, power_tolerance),
    )


def compare_solver(
    case, condition, predicted, solver: Solver, *, tolerance: float = 1e-3
):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    reference = solver.solve(case, condition)
    if reference.converged is not True:
        return (
            Check(
                "solver_convergence",
                1,
                0,
                False,
                1,
                "solver did not supply a converged result",
            ),
        )
    error_vm, error_va, error_flow = [], [], []
    expected = sum(
        value is not None
        for bus in reference.buses.values()
        for value in (bus.vm_pu, bus.va_rad)
    )
    expected += sum(
        value is not None
        for flow in reference.branches.values()
        for terminal in (flow.from_end, flow.to_end)
        for value in (terminal.p_mw, terminal.q_mvar)
    )
    for bid in reference.buses.keys() & predicted.buses.keys():
        a, b = predicted.buses[bid], reference.buses[bid]
        if a.vm_pu is not None and b.vm_pu is not None:
            error_vm.append(abs(a.vm_pu - b.vm_pu))
        if a.va_rad is not None and b.va_rad is not None:
            error_va.append(abs(math.remainder(a.va_rad - b.va_rad, 2 * math.pi)))
    for eid in reference.branches.keys() & predicted.branches.keys():
        a, b = predicted.branches[eid], reference.branches[eid]
        for i, j in ((a.from_end, b.from_end), (a.to_end, b.to_end)):
            for value, actual in ((i.p_mw, j.p_mw), (i.q_mvar, j.q_mvar)):
                if value is not None and actual is not None:
                    error_flow.append(abs(value - actual))
    missing = expected - len(error_vm) - len(error_va) - len(error_flow)
    return (
        Check(
            "solver_missing_values",
            missing,
            0,
            missing == 0 if expected else None,
            expected,
            "no reference data"
            if not expected
            else "missing predicted values"
            if missing
            else None,
        ),
        _check("solver_voltage_pu", error_vm, tolerance),
        _check("solver_angle_rad", error_va, tolerance),
        _check("solver_terminal_mw_mvar", error_flow, tolerance),
    )

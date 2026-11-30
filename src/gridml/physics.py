"""Independent checks on positive-sequence AC states."""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

from .domain import GridCase, GridSnapshot, OperatingCondition, device_state
from .operating import resolve_operating
from .pf_conditions import fixed_generator_channels, online_generators


@dataclass(frozen=True)
class Check:
    name: str
    maximum_error: float | None
    threshold: float
    passed: bool | None
    count: int
    reason: str | None = None
    applicable: bool = True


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


def ac_quantities(
    case, voltage: dict[str, complex], states=None, *, shunt_admittances=None
) -> ACState:
    states = states or {}
    shunt_admittances = shunt_admittances or {}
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
            admittance = shunt_admittances.get(shunt.id, shunt)
            injected[shunt.bus] += (
                abs(voltage[shunt.bus]) ** 2
                * case.base_mva
                * complex(admittance.g_pu, -admittance.b_pu)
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
            if point.vm_pu is not None and point.vm_pu > 0 and point.va_rad is not None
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
        quantities = ac_quantities(
            case, voltage, states, shunt_admittances=snapshot.shunt_admittances
        )
    except ValueError as error:
        return (Check("ac_inputs", 1, 0, False, 1, str(error)),)
    angle_errors, voltage_errors, voltage_setpoint_errors = [], [], []
    p_errors, q_errors, flow_errors, overloads, loading_errors = [], [], [], [], []
    set_p_errors, set_q_errors, angle_limits = [], [], []
    set_p_count = set_q_count = 0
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
        mode = actual.effective_kind or bus.kind
        if mode in {"PV", "PQ"}:
            set_p_count += 1
            if setpoint.p_mw is not None:
                set_p_errors.append(abs(setpoint.p_mw - calculated.real))
        if mode == "PQ":
            set_q_count += 1
            if setpoint.q_mvar is not None:
                set_q_errors.append(abs(setpoint.q_mvar - calculated.imag))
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
        if branch.id in quantities.terminal_mva and (
            branch.angle_min_rad is not None or branch.angle_max_rad is not None
        ):
            delta = math.remainder(
                snapshot.buses[branch.from_bus].va_rad
                - snapshot.buses[branch.to_bus].va_rad,
                2 * math.pi,
            )
            angle_limits.append(
                max(
                    0,
                    branch.angle_min_rad - delta
                    if branch.angle_min_rad is not None
                    else 0,
                    delta - branch.angle_max_rad
                    if branch.angle_max_rad is not None
                    else 0,
                )
            )
        if flow and branch.id in quantities.terminal_mva:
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
    dispatch_errors = []
    dispatch_expected = 0
    bus_modes = {bus.id: bus.kind for bus in case.buses}
    for bus, generators in online_generators(case, states).items():
        kind = bus_modes[bus]
        for index, generator in enumerate(generators):
            fixed = fixed_generator_channels(kind, index)
            planned = condition.dispatch.get(generator.id)
            result = snapshot.generators.get(generator.id)
            for required, field in zip(fixed, ("p_mw", "q_mvar"), strict=True):
                target = getattr(planned, field, None)
                if required and target is not None:
                    dispatch_expected += 1
                    value = getattr(result, field, None)
                    if value is not None:
                        dispatch_errors.append(abs(value - target))

    generator_expected = 0
    for device in case.generators:
        if not device_state(device, states).in_service:
            continue
        power = snapshot.generators.get(device.id)
        for value, low, high in (
            (power.p_mw if power else None, device.pmin_mw, device.pmax_mw),
            (power.q_mvar if power else None, device.qmin_mvar, device.qmax_mvar),
        ):
            bounded = low is not None or high is not None
            generator_expected += bounded
            if value is not None and bounded:
                generator_errors.append(
                    max(
                        0,
                        low - value if low is not None else 0,
                        value - high if high is not None else 0,
                    )
                )

    def covered(name, errors, threshold, expected):
        check = _check(name, errors, threshold)
        if not expected:
            return Check(
                name,
                None,
                threshold,
                None,
                len(errors),
                "constraint does not apply",
                False,
            )
        if len(errors) < expected and check.passed is not False:
            return Check(
                name,
                check.maximum_error,
                threshold,
                None,
                len(errors),
                f"insufficient coverage: {len(errors)}/{expected}",
            )
        return check

    return (
        _check(
            "island_reference_count",
            islands,
            0,
            "each active island requires one reference",
        ),
        covered("reference_angle_rad", angle_errors, angle_tolerance, len(islands)),
        _check("voltage_limits_pu", voltage_errors, voltage_tolerance),
        covered(
            "voltage_setpoint_pu",
            voltage_setpoint_errors,
            voltage_tolerance,
            sum(
                (snapshot.buses[b.id].effective_kind or b.kind) in {"PV", "Slack"}
                for b in case.buses
                if b.id in active
            ),
        ),
        covered("active_injection_mw", p_errors, power_tolerance, len(active)),
        covered("reactive_injection_mvar", q_errors, power_tolerance, len(active)),
        covered(
            "specified_active_injection_mw", set_p_errors, power_tolerance, set_p_count
        ),
        covered(
            "specified_reactive_injection_mvar",
            set_q_errors,
            power_tolerance,
            set_q_count,
        ),
        covered(
            "fixed_generator_dispatch_mw_mvar",
            dispatch_errors,
            power_tolerance,
            dispatch_expected,
        ),
        covered(
            "branch_angle_limits_rad", angle_limits, angle_tolerance, len(angle_limits)
        ),
        covered(
            "terminal_flow_mw_mvar",
            flow_errors,
            power_tolerance,
            4 * len(quantities.terminal_mva),
        ),
        covered("thermal_excess_mva", overloads, power_tolerance, len(overloads)),
        covered("loading_fraction", loading_errors, voltage_tolerance, len(overloads)),
        covered(
            "generator_limits_mw_mvar",
            generator_errors,
            power_tolerance,
            generator_expected,
        ),
    )


@dataclass(frozen=True)
class SolverTolerances:
    vm_pu: float = 1e-3
    va_rad: float = 1e-3
    p_mw: float = 1e-1
    q_mvar: float = 1e-1

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0 for value in vars(self).values()):
            raise ValueError("solver tolerances must be finite and nonnegative")


def solver_report(case, condition, predicted, solver: Solver, *, tolerances=None):
    limits = tolerances or SolverTolerances()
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
        ), []
    states = condition.states | reference.states
    rows = []

    def record(level, key, terminal, actual, estimate, attributes):
        for field in attributes:
            value = getattr(actual, field)
            if value is None:
                continue
            guess = getattr(estimate, field, None)
            difference = guess - value if guess is not None else None
            if difference is not None and field == "va_rad":
                difference = math.remainder(difference, 2 * math.pi)
            rows.append(
                {
                    "entity_level": level,
                    "entity_id": key,
                    "terminal": terminal,
                    "field": field,
                    "reference": value,
                    "prediction": guess,
                    "error": abs(difference) if difference is not None else None,
                    "threshold": getattr(limits, field),
                }
            )

    for bus in case.buses:
        actual = reference.buses.get(bus.id)
        if actual is not None and device_state(bus, states).in_service:
            record(
                "bus",
                bus.id,
                None,
                actual,
                predicted.buses.get(bus.id),
                ("vm_pu", "va_rad"),
            )
    for branch in case.branches:
        actual = reference.branches.get(branch.id)
        guess = predicted.branches.get(branch.id)
        if actual is not None and device_state(branch, states).in_service:
            for terminal in ("from_end", "to_end"):
                record(
                    "branch",
                    branch.id,
                    terminal,
                    getattr(actual, terminal),
                    getattr(guess, terminal, None),
                    ("p_mw", "q_mvar"),
                )
    for generator in case.generators:
        actual = reference.generators.get(generator.id)
        if actual is not None and device_state(generator, states).in_service:
            record(
                "generator",
                generator.id,
                None,
                actual,
                predicted.generators.get(generator.id),
                ("p_mw", "q_mvar"),
            )
    missing = sum(row["error"] is None for row in rows)
    checks = [
        Check(
            "solver_missing_values",
            missing,
            0,
            missing == 0 if rows else None,
            len(rows),
            "missing predicted values"
            if missing
            else "no reference data"
            if not rows
            else None,
        )
    ]
    for field, name in (
        ("vm_pu", "solver_voltage_pu"),
        ("va_rad", "solver_angle_rad"),
        ("p_mw", "solver_active_mw"),
        ("q_mvar", "solver_reactive_mvar"),
    ):
        checks.append(
            _check(
                name,
                [
                    row["error"]
                    for row in rows
                    if row["field"] == field and row["error"] is not None
                ],
                getattr(limits, field),
            )
        )
    return tuple(checks), rows


def compare_solver(
    case, condition, predicted, solver: Solver, *, tolerance=None, tolerances=None
):
    if tolerance is not None and tolerances is not None:
        raise ValueError("choose legacy tolerance or per-variable solver tolerances")
    limits = (
        SolverTolerances(tolerance, tolerance, tolerance, tolerance)
        if tolerance is not None
        else tolerances
    )
    return solver_report(case, condition, predicted, solver, tolerances=limits)[0]

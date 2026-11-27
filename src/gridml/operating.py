"""Resolve operating inputs and optional historical overrides in canonical units."""

from collections import defaultdict
from dataclasses import dataclass

from .domain import (
    BusInput,
    GridCase,
    GridSnapshot,
    OperatingCondition,
    Power,
    SwitchState,
    device_state,
)


@dataclass(frozen=True)
class ResolvedOperating:
    states: dict[str, SwitchState]
    buses: dict[str, BusInput]
    demand: dict[str, Power]


def resolve_operating(
    case: GridCase, condition: OperatingCondition, frame: GridSnapshot | None = None
) -> ResolvedOperating:
    states = condition.states | (frame.states if frame else {})
    loads, dispatch = defaultdict(list), defaultdict(list)
    for item in case.loads:
        if device_state(item, states).in_service:
            loads[item.bus].append(
                frame.loads.get(item.id, Power())
                if frame
                else condition.load.get(item.id, item)
            )
    for item in case.generators:
        if device_state(item, states).in_service:
            dispatch[item.bus].append(
                frame.generators.get(item.id, Power())
                if frame
                else condition.dispatch.get(item.id, Power())
            )

    def total(rows, field):
        values = [getattr(row, field) for row in rows]
        return sum(values) if all(value is not None for value in values) else None

    schedules, demand = {}, {}
    for bus in case.buses:
        explicit = condition.buses.get(bus.id, BusInput())
        recorded = frame.buses.get(bus.id) if frame else None
        kind = (recorded.effective_kind or bus.kind) if recorded else bus.kind
        pd, qd = (
            total(loads[bus.id], field) if loads[bus.id] else None
            for field in ("p_mw", "q_mvar")
        )
        demand[bus.id] = Power(p_mw=pd, q_mvar=qd)

        def injection(field, allowed):
            if not device_state(bus, states).in_service or kind not in allowed:
                return None
            value = getattr(recorded if frame and recorded else explicit, field)
            if value is not None and (not frame or recorded):
                return value
            if not (loads[bus.id] or dispatch[bus.id]):
                return None
            p, q = total(dispatch[bus.id], field), total(loads[bus.id], field)
            return p - q if p is not None and q is not None else None

        schedules[bus.id] = BusInput(
            p_mw=injection("p_mw", {"PQ", "PV"}),
            q_mvar=injection("q_mvar", {"PQ"}),
            vm_set_pu=(
                frame.voltage_setpoints.get(bus.id) if frame else explicit.vm_set_pu
            )
            if kind in {"PV", "Slack"}
            else None,
            va_set_rad=explicit.va_set_rad if kind == "Slack" else None,
        )
    return ResolvedOperating(states, schedules, demand)


def operating_topology_issue(case, states):
    """Check positive-sequence supply topology without inventing device states."""
    active = {bus.id for bus in case.buses if device_state(bus, states).in_service}
    if not active:
        return "no in-service buses"
    neighbors = {key: set() for key in active}
    for edge in case.branches:
        if not device_state(edge, states).in_service:
            continue
        if edge.from_bus not in active or edge.to_bus not in active:
            return f"in-service branch {edge.id} has an unavailable terminal"
        neighbors[edge.from_bus].add(edge.to_bus)
        neighbors[edge.to_bus].add(edge.from_bus)
    for device in (*case.generators, *case.loads, *case.shunts):
        if device_state(device, states).in_service and device.bus not in active:
            return f"in-service device {device.id} has an unavailable terminal"
    slack = {bus.id for bus in case.buses if bus.kind == "Slack"}
    unseen = active.copy()
    while unseen:
        todo, island = [next(iter(unseen))], set()
        while todo:
            bus = todo.pop()
            if bus not in island:
                island.add(bus)
                todo.extend(neighbors[bus] - island)
        unseen.difference_update(island)
        if len(island & slack) != 1:
            return "each in-service island requires exactly one Slack bus"
    return None

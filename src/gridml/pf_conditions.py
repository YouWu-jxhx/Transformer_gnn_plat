"""Fixed controls under the project's MATPOWER AC-PF convention."""

import math
from collections import defaultdict

from .domain import Power, device_state

POWER_ATOL = 1e-4  # MW or Mvar, consistent with the existing AC balance check
CONTROL_ATOL = 1e-6  # p.u. or radians, consistent with existing voltage checks


def fixed_pf_modes(case, result, states):
    return all(
        row.effective_kind in {None, bus.kind}
        for bus in case.buses
        if device_state(bus, states).in_service and (row := result.buses.get(bus.id))
    )


def online_generators(case, states):
    by_bus = defaultdict(list)
    for gen in case.generators:
        if device_state(gen, states).in_service:
            by_bus[gen.bus].append(gen)
    return by_bus


def fixed_generator_channels(kind, index):
    # MATPOWER pfsoln adjusts all PV/ref Qg, and only the first online Pg at each ref.
    return (kind in {"PQ", "PV"} or (kind == "Slack" and index > 0), kind == "PQ")


def _required(issue, entity, first, second, *, atol):
    if first is None or second is None:
        return f"{issue}: {entity}: missing input or reference"
    if not math.isclose(first, second, rel_tol=0, abs_tol=atol):
        return f"{issue}: {entity}: input and reference differ"
    return None


def reference_control_issue(frame, reference, case, states):
    by_bus = online_generators(case, states)
    for bus in case.buses:
        if not device_state(bus, states).in_service:
            continue
        a, b = frame.buses.get(bus.id), reference.buses.get(bus.id)
        if a is None or b is None:
            return f"bus_observation: {bus.id}: missing input or reference"
        fields = []
        if bus.kind in {"PQ", "PV"}:
            fields.append(("fixed_bus_p", a.p_mw, b.p_mw, POWER_ATOL))
        if bus.kind == "PQ":
            fields.append(("fixed_bus_q", a.q_mvar, b.q_mvar, POWER_ATOL))
        if bus.kind in {"PV", "Slack"}:
            vm = frame.voltage_setpoints.get(bus.id)
            fields.extend(
                (
                    (
                        "bus_voltage_setpoint",
                        vm,
                        reference.voltage_setpoints.get(bus.id),
                        CONTROL_ATOL,
                    ),
                    ("controlled_bus_vm", vm, b.vm_pu, CONTROL_ATOL),
                )
            )
        if bus.kind == "Slack":
            if a.va_rad is None or b.va_rad is None:
                return f"slack_reference_angle: {bus.id}: missing input or reference"
            if abs(math.remainder(a.va_rad - b.va_rad, 2 * math.pi)) > CONTROL_ATOL:
                return f"slack_reference_angle: {bus.id}: input and reference differ"
        for key, left, right, limit in fields:
            if issue := _required(key, bus.id, left, right, atol=limit):
                return issue
        devices = by_bus[bus.id]
        for index, gen in enumerate(devices):
            p_fixed, q_fixed = fixed_generator_channels(bus.kind, index)
            left = frame.generators.get(gen.id, Power())
            right = reference.generators.get(gen.id, Power())
            for fixed, key, a_value, b_value in (
                (p_fixed, "fixed_generator_p", left.p_mw, right.p_mw),
                (q_fixed, "fixed_generator_q", left.q_mvar, right.q_mvar),
            ):
                if fixed and (
                    issue := _required(key, gen.id, a_value, b_value, atol=POWER_ATOL)
                ):
                    return issue
            if bus.kind in {"PV", "Slack"}:
                # A legacy bus-level setpoint uniquely specifies the sole online generator.
                fallback_a = (
                    frame.voltage_setpoints.get(bus.id) if len(devices) == 1 else None
                )
                fallback_b = (
                    reference.voltage_setpoints.get(bus.id)
                    if len(devices) == 1
                    else None
                )
                if issue := _required(
                    "generator_voltage_setpoint",
                    gen.id,
                    frame.generator_voltage_setpoints.get(gen.id, fallback_a),
                    reference.generator_voltage_setpoints.get(gen.id, fallback_b),
                    atol=CONTROL_ATOL,
                ):
                    return issue

    for group, channel, fields, atol in (
        (case.loads, "loads", ("p_mw", "q_mvar"), POWER_ATOL),
        (case.shunts, "shunt_admittances", ("g_pu", "b_pu"), CONTROL_ATOL),
    ):
        for device in group:
            if not device_state(device, states).in_service:
                continue
            a = getattr(frame, channel).get(device.id)
            b = getattr(reference, channel).get(device.id)
            for field in fields:
                if issue := _required(
                    f"{channel}.{field}",
                    device.id,
                    getattr(a, field, None),
                    getattr(b, field, None),
                    atol=atol,
                ):
                    return issue
    # Branch electrical parameters already belong to the shared case. The AC-CFM
    # adapter verifies row identity (including R/X/B, tap, shift and rating).
    return None

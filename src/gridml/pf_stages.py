"""Strict AC-CFM PF pairing and exogenous physical identity."""

import hashlib
import json

from .domain import BusInput, PowerFlowProvenance, device_state
from .operating import operating_topology_issue
from .pf_conditions import reference_control_issue
from .task_inputs import PF_STAGES, fixed_pf_modes, pf_exogenous_input


def pf_fingerprint(case, condition):
    """Physical input identity deliberately excludes observation time, source and case ID."""
    groups = ("buses", "branches", "generators", "loads", "shunts")
    equipment = {}
    for name in groups:
        equipment[name] = [
            {
                **item.model_dump(
                    mode="json",
                    exclude={"origin", "in_service", "angle_min_rad", "angle_max_rad"},
                ),
                **{
                    key: value
                    for key in ("angle_min_rad", "angle_max_rad")
                    if (value := getattr(item, key, None)) is not None
                },
                "state": device_state(item, condition.states).model_dump(),
            }
            for item in sorted(getattr(case, name), key=lambda d: d.id)
        ]
    view = condition.model_dump(
        mode="json",
        include={"buses", "load", "dispatch", "generator_voltage_setpoints"},
    )
    payload = (case.base_mva, case.frequency_hz, equipment, view)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _scope(case, frame, states):
    scope = set(frame.observed_devices or ())
    live_buses = {
        b.id for b in case.buses if b.id in scope and device_state(b, states).in_service
    }
    if not live_buses:
        return None
    # Every electrical connection incident to a scoped live bus must be represented
    # or explicitly out of service. An unobserved cross-island link is not an open line.
    for branch in case.branches:
        terminals = {branch.from_bus, branch.to_bus}
        if live_buses & terminals and device_state(branch, states).in_service:
            if not terminals <= live_buses or branch.id not in scope:
                return None
    if frame.stage == "verification_pf_input" and any(
        d.bus in live_buses
        and device_state(d, states).in_service
        and d.id not in frame.shunt_admittances
        for d in case.shunts
    ):
        return None
    for equipment in (*case.generators, *case.loads, *case.shunts):
        if (
            equipment.bus in live_buses
            and device_state(equipment, states).in_service
            and equipment.id not in scope
        ):
            return None
    buses = []
    for bus in case.buses:
        if bus.id not in live_buses:
            continue
        point = frame.buses.get(bus.id)
        if point is None:
            return None
        buses.append(bus.model_copy(update={"kind": point.effective_kind or bus.kind}))
    shunts = tuple(
        device.model_copy(update=frame.shunt_admittances[device.id].model_dump())
        if device.id in frame.shunt_admittances
        else device
        for device in case.shunts
        if device.bus in live_buses
    )
    return case.model_copy(
        update={
            "shunts": shunts,
            "buses": tuple(buses),
            "branches": tuple(
                b for b in case.branches if {b.from_bus, b.to_bus} <= live_buses
            ),
            **{
                name: tuple(d for d in getattr(case, name) if d.bus in live_buses)
                for name in ("generators", "loads")
            },
        }
    )


def _lineage(frame):
    return frame.generation, frame.local_depth, frame.graph_parent


def _reference_issue(frame, result, case, states):
    if (
        result is None
        or result.stage != PF_STAGES[frame.stage]
        or _lineage(frame) != _lineage(result)
    ):
        return "reference_lineage: missing matching PF result"
    if result.converged is not True:
        return "reference_not_converged: PF result is not explicitly converged"
    live = {d.id for d in case.devices if device_state(d, states).in_service}
    buses = {b.id for b in case.buses}
    observed = set(result.observed_devices or ())
    if not live <= observed or buses != observed & result.buses.keys():
        return "reference_observation_scope: device observations do not match the PF island"
    if any(
        device_state(d, states) != device_state(d, states | result.states)
        for d in case.devices
    ):
        return "reference_device_states: operating states differ"
    if not fixed_pf_modes(case, result, states):
        return "unsupported PF bus mode transition (including PV/PQ or Slack)"
    if any(
        result.buses[key].vm_pu is None
        or result.buses[key].vm_pu <= 0
        or result.buses[key].va_rad is None
        for key in buses
    ):
        return "reference_voltage: invalid or missing voltage"
    return reference_control_issue(frame, result, case, states)


def _matching_reference(frame, result, case, states, *, reasons=None):
    issue = _reference_issue(frame, result, case, states)
    if issue is not None and reasons is not None:
        reasons.append(issue)
    return issue is None


def power_flow_stages(
    sample,
    *,
    inference=False,
    physics_only=False,
    legacy_inputs=False,
    legacy_slack=False,
    exclusions=None,
):
    if sample.power_flow_origin or not sample.trajectory or not sample.simulation:
        return (sample,)
    frames = sample.trajectory.frames
    views = []
    for index, frame in enumerate(frames):
        if frame.stage not in PF_STAGES:
            continue
        key = f"{sample.id}@pf:{index}"
        states = sample.condition.states | frame.states
        case = _scope(sample.case, frame, states)
        topology_issue = (
            operating_topology_issue(case, states) if case is not None else None
        )
        if case is None or topology_issue:
            if exclusions is not None:
                exclusions[key] = (
                    f"input_topology: {topology_issue}"
                    if topology_issue
                    else "input_observation_scope: incomplete observed island"
                )
            continue
        buses = {}
        for bus in case.buses:
            row = frame.buses[bus.id]
            vm = frame.voltage_setpoints.get(bus.id)
            if (
                (bus.kind in {"PV", "Slack"} and (vm is None or vm <= 0))
                or (bus.kind == "Slack" and row.va_rad is None)
                or (bus.kind == "PQ" and (row.p_mw is None or row.q_mvar is None))
                or (bus.kind == "PV" and row.p_mw is None)
            ):
                if exclusions is not None:
                    exclusions[key] = f"fixed_bus_input: {bus.id}: missing PF input"
                break
            buses[bus.id] = BusInput(
                p_mw=row.p_mw if bus.kind in {"PQ", "PV"} else None,
                q_mvar=row.q_mvar if bus.kind == "PQ" else None,
                vm_set_pu=vm if bus.kind in {"PV", "Slack"} else None,
                va_set_rad=row.va_rad if bus.kind == "Slack" else None,
            )
        else:
            device_keys = {d.id for d in case.devices}

            def scoped(data):
                return {k: v for k, v in data.items() if k in device_keys}

            condition = sample.condition.model_copy(
                update={
                    "time_s": frame.time_s,
                    "buses": buses,
                    "load": scoped(frame.loads),
                    "dispatch": scoped(frame.generators),
                    "states": scoped(states),
                    "generator_voltage_setpoints": scoped(
                        frame.generator_voltage_setpoints
                    ),
                }
            )
            candidate = frames[index + 1] if index + 1 < len(frames) else None
            reference = None
            # Inference never reads the outcome, including its convergence or coordinate.
            if not inference:
                reasons = []
                matched = _matching_reference(
                    frame, candidate, case, states, reasons=reasons
                )
                if not matched and exclusions is not None:
                    exclusions[key] = reasons[0]
                if not matched and reasons[0].startswith("unsupported PF bus mode"):
                    continue
                if matched:
                    reference = candidate.model_copy(
                        update={
                            **{
                                name: scoped(getattr(candidate, name))
                                for name in (
                                    "buses",
                                    "branches",
                                    "generators",
                                    "loads",
                                    "states",
                                    "voltage_setpoints",
                                    "generator_voltage_setpoints",
                                    "shunt_admittances",
                                )
                            },
                            "static_shunts": tuple(
                                shunt
                                for shunt in candidate.static_shunts
                                if shunt in device_keys
                            ),
                            "observed_devices": tuple(
                                sorted(device_keys & set(candidate.observed_devices))
                            ),
                        }
                    )
                elif not physics_only or (
                    candidate
                    and candidate.stage == PF_STAGES[frame.stage]
                    and candidate.converged is False
                ):
                    continue
            if not legacy_inputs:
                condition = pf_exogenous_input(
                    sample.model_copy(update={"case": case, "condition": condition}),
                    legacy_slack=legacy_slack,
                ).condition
            identity = pf_fingerprint(case, condition)
            provenance = PowerFlowProvenance(
                sample_id=sample.id,
                episode_id=sample.trajectory.id,
                condition_id=sample.condition.id,
                input_coordinate=frame.time_s,
                result_coordinate=reference.time_s if reference else None,
                converged=True if reference else None,
                axis=sample.trajectory.time_axis,
                stage=frame.stage,
                generation=frame.generation,
                local_depth=frame.local_depth,
                graph_parent=frame.graph_parent,
                input_fingerprint=identity,
            )
            views.append(
                sample.model_copy(
                    update={
                        "id": f"{sample.id}@pf:{index}",
                        "case": case,
                        "condition": condition,
                        "snapshot": reference,
                        "trajectory": None,
                        "measurements": sample.measurements.model_copy(
                            update={
                                "records": tuple(
                                    m
                                    for m in sample.measurements.records
                                    if m.device_id in device_keys
                                )
                            }
                        ),
                        "initial_fault": None,
                        "power_flow_input": frame.time_s,
                        "power_flow_origin": provenance,
                        "groups": {
                            **sample.groups,
                            "episode": sample.trajectory.id,
                            "source_group": sample.groups.get(
                                "source_group", sample.origin.raw_id
                            ),
                            "operating_condition": sample.groups.get(
                                "operating_condition", sample.condition.id
                            ),
                            "pf_input": identity,
                        },
                    }
                )
            )
    return tuple(views)

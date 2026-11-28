"""Task-specific interpretation of canonical observations without reading raw simulator files."""

from .domain import BusInput, Power, Sample, device_state
from .event_inputs import event_kind_issue
from .operating import operating_topology_issue, resolve_operating

PF_STAGES = {"ac_pf_input": "ac_pf", "verification_pf_input": "verification_pf"}


def fixed_pf_modes(case, result, states):
    return all(
        row.effective_kind in {None, bus.kind}
        for bus in case.buses
        if device_state(bus, states).in_service and (row := result.buses.get(bus.id))
    )


def pf_exogenous_input(sample: Sample) -> Sample:
    """Remove solver guesses/free controls, preserving separate generator schedules."""
    condition = sample.condition
    bus_modes = {bus.id: bus.kind for bus in sample.case.buses}
    dispatch = {}
    for generator in sample.case.generators:
        mode = bus_modes[generator.bus]
        known = condition.dispatch.get(generator.id)
        if (
            known
            and device_state(generator, condition.states).in_service
            and mode in {"PV", "PQ"}
        ):
            dispatch[generator.id] = Power(
                p_mw=known.p_mw, q_mvar=known.q_mvar if mode == "PQ" else None
            )
    return sample.model_copy(
        update={"condition": condition.model_copy(update={"dispatch": dispatch})}
    )


def power_flow_view(sample: Sample, *, use_reference: bool = True) -> Sample:
    """Select the first usable pre-solve input, independently of its outcome."""
    if (
        sample.snapshot is not None
        or sample.power_flow_input is not None
        or not sample.simulation
        or not sample.trajectory
    ):
        return sample
    for i, frame in enumerate(sample.trajectory.frames):
        if frame.stage not in PF_STAGES or frame.observed_devices is None:
            continue
        states = sample.condition.states | frame.states
        active = {
            d.id
            for d in (
                *sample.case.buses,
                *sample.case.branches,
                *sample.case.generators,
                *sample.case.loads,
            )
            if device_state(d, states).in_service
        }
        if not active or not active <= set(frame.observed_devices):
            continue
        buses, equipment = [], {}
        for bus in sample.case.buses:
            row = frame.buses.get(bus.id)
            kind = (row.effective_kind or bus.kind) if row else bus.kind
            buses.append(bus.model_copy(update={"kind": kind}))
            if bus.id not in active or not row:
                continue
            vm = frame.voltage_setpoints.get(bus.id)
            if kind in {"Slack", "PV"} and vm is None:
                break
            equipment[bus.id] = BusInput(
                p_mw=row.p_mw if kind in {"PV", "PQ"} else None,
                q_mvar=row.q_mvar if kind == "PQ" else None,
                vm_set_pu=vm if kind in {"Slack", "PV"} else None,
                va_set_rad=row.va_rad if kind == "Slack" else None,
            )
        else:
            following = sample.trajectory.frames[i + 1 : i + 2]
            reference = None
            if use_reference and following:
                result = following[0]
                if (
                    result.stage == PF_STAGES[frame.stage]
                    and (result.generation, result.local_depth, result.graph_parent)
                    == (frame.generation, frame.local_depth, frame.graph_parent)
                    and result.observed_devices is not None
                    and active <= set(result.observed_devices)
                    and frame.shunt_admittances == result.shunt_admittances
                    and all(
                        device_state(d, states)
                        == device_state(d, states | result.states)
                        for d in sample.case.devices
                    )
                ):
                    reference = result
            condition = sample.condition.model_copy(
                update={
                    "time_s": frame.time_s,
                    "buses": equipment,
                    "load": frame.loads,
                    "dispatch": frame.generators,
                    "states": states,
                }
            )
            shunts = tuple(
                d.model_copy(update=frame.shunt_admittances[d.id].model_dump())
                if d.id in frame.shunt_admittances
                else d
                for d in sample.case.shunts
            )
            case = sample.case.model_copy(
                update={"buses": tuple(buses), "shunts": shunts}
            )
            if operating_topology_issue(case, states):
                continue
            return sample.model_copy(
                update={
                    "case": case,
                    "condition": condition,
                    "snapshot": reference,
                    "power_flow_input": frame.time_s,
                }
            )
    return sample


def event_quality(sample: Sample) -> tuple[str, ...]:
    kinds = {
        d.id: kind
        for kind, devices in (
            ("bus", sample.case.buses),
            ("branch", sample.case.branches),
            ("generator", sample.case.generators),
            ("load", sample.case.loads),
            ("shunt", sample.case.shunts),
        )
        for d in devices
    }
    unknown = [
        issue
        for event in (sample.trajectory.events if sample.trajectory else ())
        if (issue := event_kind_issue(event, kinds.get(event.device_id)))
    ]
    if not sample.simulation:
        return tuple(sorted(set(unknown)))
    flags = sample.simulation.quality_flags
    reasons = unknown + [
        flag
        for flag in flags
        if flag
        in {
            "ledger_requires_review",
            "missing_event_journal",
            "missing_after_initial",
            "incomplete_simulation",
        }
        or flag.startswith("unmapped_protection_action")
    ]
    if (
        sample.simulation.status == "review_ledger"
        and "ledger_requires_review" not in reasons
    ):
        reasons.append("ledger_requires_review")
    if sample.simulation.status not in {
        "completed_model",
        "review_ledger",
        "model_opf_trip",
    }:
        reasons.append("incomplete_simulation")
    return tuple(sorted(set(reasons)))


def fault_input_frame(sample, context="as_recorded", *, post_input="topology"):
    if not sample.trajectory:
        if context != "as_recorded" and sample.groups.get("fault_context") != context:
            raise ValueError(f"no attested operating input for {context}")
        if post_input == "solved":
            raise ValueError(
                "solved post-contingency input requires an observed trajectory"
            )
        return None
    frames = sample.trajectory.frames
    if context == "as_recorded":
        return next(
            (
                frame
                for frame in reversed(frames)
                if frame.time_s <= sample.condition.time_s
            ),
            None,
        )
    stage = "pre_operating_point" if context == "pre_contingency" else "after_initial"
    points = [f for f in frames if f.stage == stage]
    if not sample.initial_fault or len(points) != 1:
        raise ValueError(
            f"{context} requires the recorded initial disturbance and one {stage} frame"
        )
    initial = points[0]
    if post_input != "solved":
        return initial
    initial_states = sample.condition.states | initial.states
    inventory = sample.case.devices
    active = {d.id for d in inventory if device_state(d, initial_states).in_service}
    if (
        set(sample.initial_fault.device_ids) & active
        or not sample.initial_fault.device_ids
    ):
        raise ValueError(
            "post-contingency status does not confirm the initial disturbance"
        )
    event_cutoffs = [
        e.time_s for e in sample.trajectory.events if e.time_s > initial.time_s
    ]
    next_action = min(event_cutoffs, default=float("inf"))
    for frame in frames:
        if frame.time_s < initial.time_s:
            continue
        if frame.time_s >= next_action:
            break
        if (
            frame.stage not in {"after_initial", "ac_pf", "verification_pf"}
            or frame.converged is not True
        ):
            continue
        states = sample.condition.states | frame.states
        if any(
            device_state(d, states) != device_state(d, initial_states)
            for d in inventory
        ):
            break
        if frame.observed_devices is None or not active <= set(frame.observed_devices):
            continue
        if any(
            (row := frame.buses.get(d.id)) is None
            or any(v is None for v in (row.vm_pu, row.va_rad, row.p_mw, row.q_mvar))
            or row.vm_pu <= 0
            for d in sample.case.buses
            if d.id in active
        ):
            continue
        if all(
            (row := values.get(d.id)) is not None
            and row.p_mw is not None
            and row.q_mvar is not None
            for devices, values in (
                (sample.case.generators, frame.generators),
                (sample.case.loads, frame.loads),
            )
            for d in devices
            if d.id in active
        ):
            return frame
    raise ValueError("no complete solved post-contingency state before the next event")


def fault_input_view(sample, context="as_recorded", *, post_input="topology"):
    frame = fault_input_frame(sample, context, post_input=post_input)
    if frame is None:
        return sample
    updates = {"states": sample.condition.states | frame.states}
    if context != "as_recorded":
        updates["time_s"] = frame.time_s
    return sample.model_copy(
        update={"condition": sample.condition.model_copy(update=updates)}
    )


def power_flow_eligibility(sample):
    sample = power_flow_view(sample)
    issue = operating_topology_issue(sample.case, sample.condition.states)
    if issue:
        return "unsuitable", issue
    reference = sample.snapshot
    if (
        reference is not None
        and reference.converged is True
        and not fixed_pf_modes(sample.case, reference, sample.condition.states)
    ):
        return (
            "unsuitable",
            "unsupported PF bus mode transition (including PV/PQ or Slack)",
        )
    if reference is not None and reference.converged is False:
        return "unsuitable", "known nonconverged PF"
    if (
        reference is not None
        and reference.converged is True
        and reference.stage in {None, "ac_pf", "verification_pf"}
        and any(
            row.vm_pu is not None and row.va_rad is not None
            for row in reference.buses.values()
        )
    ):
        return "supervised", "valid paired AC PF reference"
    schedule = resolve_operating(sample.case, sample.condition).buses
    if any(row.p_mw is not None or row.q_mvar is not None for row in schedule.values()):
        return "physics_only", "usable schedule with no valid paired reference"
    return "unsuitable", "missing AC operating injections"

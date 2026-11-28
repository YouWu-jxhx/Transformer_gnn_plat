"""Task-specific interpretation of canonical observations without reading raw simulator files."""

from .domain import BusInput, Sample, device_state
from .operating import operating_topology_issue, resolve_operating

PF_STAGES = {"ac_pf_input": "ac_pf", "verification_pf_input": "verification_pf"}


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
    unknown = (
        ["unknown_event_kind"]
        if sample.trajectory
        and any(
            event.kind in {"unknown", "unknown_protection"}
            for event in sample.trajectory.events
        )
        else []
    )
    if not sample.simulation:
        return tuple(unknown)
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


def fault_input_view(sample, context="as_recorded"):
    if not sample.trajectory:
        if context != "as_recorded" and sample.groups.get("fault_context") != context:
            raise ValueError(f"no attested operating input for {context}")
        return sample
    if context != "as_recorded":
        stage = (
            "pre_operating_point" if context == "pre_contingency" else "after_initial"
        )
        points = [f for f in sample.trajectory.frames if f.stage == stage]
        if not sample.initial_fault or len(points) != 1:
            raise ValueError(
                f"{context} requires the recorded initial disturbance and one {stage} frame"
            )
        frame = points[0]
        return sample.model_copy(
            update={
                "condition": sample.condition.model_copy(
                    update={
                        "time_s": frame.time_s,
                        "states": sample.condition.states | frame.states,
                    }
                )
            }
        )
    frame = next(
        (
            item
            for item in reversed(sample.trajectory.frames)
            if item.time_s <= sample.condition.time_s
        ),
        None,
    )
    if frame is None:
        return sample
    states = sample.condition.states | frame.states
    return sample.model_copy(
        update={"condition": sample.condition.model_copy(update={"states": states})}
    )


def power_flow_eligibility(sample):
    sample = power_flow_view(sample)
    issue = operating_topology_issue(sample.case, sample.condition.states)
    if issue:
        return "unsuitable", issue
    reference = sample.snapshot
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

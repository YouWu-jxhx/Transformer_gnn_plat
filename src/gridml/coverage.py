"""Per-frame measurements over expected in-service inventories."""

from .domain import device_state

LEGACY_COVERAGE = ("bus", "branch", "voltage_magnitude", "voltage_angle", "branch_flow")
COVERAGE_FIELDS = (
    *LEGACY_COVERAGE,
    "net_injection",
    "branch_loading",
    "generator",
    "generator_output",
    "load",
    "load_demand",
    "device_state",
)


def frame_coverage(sample, frame):
    states = sample.condition.states | frame.states
    stage_usable = (
        frame.stage is None
        or frame.stage == "pre_operating_point"
        or frame.converged is True
    )
    scope = None if frame.observed_devices is None else set(frame.observed_devices)

    def collect(devices, records, predicates):
        live = [d.id for d in devices if device_state(d, states).in_service]
        available = {
            key: records[key]
            for key in live
            if key in records and (scope is None or key in scope)
        }
        result = {}
        for label, ok in predicates.items():
            count = sum(ok(row) for row in available.values())
            result[label] = {
                "observed": count,
                "expected": len(live),
                "fraction": count / len(live) if live else None,
            }
        disposition = {
            "absent": sum(not device_state(d, states).present for d in devices),
            "offline": sum(
                device_state(d, states).present
                and not device_state(d, states).in_service
                for d in devices
            ),
            "online_unobserved": len(live) - len(available),
        }
        return result, disposition

    bus, bus_states = collect(
        sample.case.buses,
        frame.buses,
        {
            "bus": lambda v: True,
            "voltage_magnitude": lambda v: stage_usable and v.vm_pu is not None,
            "voltage_angle": lambda v: stage_usable and v.va_rad is not None,
            "net_injection": lambda v: (
                stage_usable and v.p_mw is not None and v.q_mvar is not None
            ),
        },
    )
    branch_records = frame.branches
    if scope is not None:
        branch_records = {
            d.id: frame.branches.get(d.id)
            for d in sample.case.branches
            if d.id in scope
        }
    branch, branch_states = collect(
        sample.case.branches,
        branch_records,
        {
            "branch": lambda v: True,
            "branch_flow": lambda v: (
                stage_usable
                and v is not None
                and all(
                    p is not None
                    for end in (v.from_end, v.to_end)
                    for p in (end.p_mw, end.q_mvar)
                )
            ),
        },
    )
    rated, _ = collect(
        tuple(edge for edge in sample.case.branches if edge.rate_mva is not None),
        branch_records,
        {
            "branch_loading": lambda v: (
                stage_usable and v is not None and v.loading_fraction is not None
            )
        },
    )
    branch.update(rated)
    generator, generator_states = collect(
        sample.case.generators,
        frame.generators,
        {
            "generator": lambda v: True,
            "generator_output": lambda v: (
                stage_usable and v.p_mw is not None and v.q_mvar is not None
            ),
        },
    )
    load, load_states = collect(
        sample.case.loads,
        frame.loads,
        {
            "load": lambda v: True,
            "load_demand": lambda v: v.p_mw is not None and v.q_mvar is not None,
        },
    )
    known_states = (
        (set(frame.states) | scope)
        if scope is not None
        else (
            set(frame.states)
            | set(frame.buses)
            | set(frame.branches)
            | set(frame.generators)
            | set(frame.loads)
        )
    )
    seen = sum(d.id in known_states for d in sample.case.devices)
    inventory = len(sample.case.devices)
    return {
        "coordinate": frame.time_s,
        "coverage": {
            **bus,
            **branch,
            **generator,
            **load,
            "device_state": {
                "observed": seen,
                "expected": inventory,
                "fraction": seen / inventory,
            },
        },
        "disposition": {
            "bus": bus_states,
            "branch": branch_states,
            "generator": generator_states,
            "load": load_states,
        },
    }


def window_has_coverage(sample, start, history, minimum, feature_minima=None):
    if sample.trajectory is None or start < 0 or history < 1:
        return False
    frames = sample.trajectory.frames[start : start + history]
    if len(frames) != history:
        return False
    reports = [frame_coverage(sample, frame)["coverage"] for frame in frames]
    limits = {**dict.fromkeys(LEGACY_COVERAGE, minimum), **(feature_minima or {})}
    for name, limit in limits.items():
        if name not in COVERAGE_FIELDS or not 0 <= limit <= 1:
            raise ValueError(f"invalid coverage threshold for {name}")
        seen = sum(report[name]["observed"] for report in reports)
        wanted = sum(report[name]["expected"] for report in reports)
        if wanted and seen < wanted * limit:
            return False
    return True

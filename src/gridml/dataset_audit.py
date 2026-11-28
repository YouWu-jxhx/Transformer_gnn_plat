"""Quality evidence for dataset records and trajectory eligibility."""

import hashlib
import json
from collections import Counter

from .coverage import frame_coverage, window_has_coverage
from .domain import device_state
from .operating import operating_topology_issue
from .task_inputs import power_flow_eligibility


def mapped_topology_key(sample) -> str:
    """Exact undirected topology over stable bus IDs, preserving parallel multiplicity."""
    case = sample.case
    states = sample.condition.states
    edges = sorted(
        tuple(sorted((b.from_bus, b.to_bus)))
        for b in case.branches
        if device_state(b, states).in_service
    )
    nodes = sorted(bus.id for bus in case.buses if device_state(bus, states).in_service)
    payload = json.dumps((nodes, edges), separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def topology_key(sample, *, installed=False) -> str:
    """Renumbering-invariant multigraph signature. Unresolved classes are grouped conservatively."""
    case = sample.case
    states = sample.condition.states
    active = {
        b.id for b in case.buses if installed or device_state(b, states).in_service
    }
    adjacent = {key: [] for key in active}
    for edge in case.branches:
        if (installed or device_state(edge, states).in_service) and {
            edge.from_bus,
            edge.to_bus,
        } <= active:
            adjacent[edge.from_bus].append(edge.to_bus)
            adjacent[edge.to_bus].append(edge.from_bus)
    labels = {key: str(len(row)) for key, row in adjacent.items()}

    def digest(value):
        return hashlib.sha256(
            json.dumps(value, separators=(",", ":")).encode()
        ).hexdigest()

    profiles = [sorted(Counter(labels.values()).items())]
    for _ in range(min(len(active), 8)):
        newer = {
            key: digest((labels[key], sorted(labels[n] for n in neighbors)))
            for key, neighbors in adjacent.items()
        }
        counts = Counter(newer.values())
        profiles.append(sorted(counts.items()))
        if len(counts) == len(profiles[-2]):
            break
        labels = newer
    unseen, components = set(active), []
    while unseen:
        stack = [unseen.pop()]
        size = edges = 0
        while stack:
            node = stack.pop()
            size += 1
            edges += len(adjacent[node])
            next_nodes = unseen.intersection(adjacent[node])
            unseen.difference_update(next_nodes)
            stack.extend(next_nodes)
        components.append((size, edges // 2))
    return digest((sorted(components), profiles))


def _counts(counter):
    return dict(sorted(counter.items()))


def audit_samples(
    samples, *, history=2, horizon=2, minimum_coverage=0.0, feature_coverage=None
):
    if history < 1 or horizon < 1 or not 0 <= minimum_coverage <= 1:
        raise ValueError("quality history and horizon must be positive")
    episodes = Counter(s.trajectory.id for s in samples if s.trajectory)
    sources = Counter(
        s.groups.get("source_group", f"{s.origin.source}:{s.origin.raw_id}")
        for s in samples
    )
    cases = Counter(s.case.id for s in samples)
    initial_faults = Counter()
    events = Counter()
    loads = Counter()
    statuses = Counter()
    coverage = Counter()
    flags = Counter()
    issues = {}
    trajectories = []
    missing = Counter()
    convergence = Counter()
    loss = []
    configurations = {}
    pf_status = {}
    for sample in samples:
        sample_issues = set()
        category, reason = power_flow_eligibility(sample)
        pf_status[sample.id] = {"status": category, "reason": reason}
        topology_issue = operating_topology_issue(sample.case, sample.condition.states)
        if topology_issue:
            sample_issues.add(f"operating_topology:{topology_issue}")
        trajectory = sample.trajectory
        simulation = sample.simulation
        if sample.initial_fault:
            initial_faults[sample.initial_fault.id] += 1
        elif "initial_fault" in sample.groups:
            initial_faults[sample.groups["initial_fault"]] += 1
        if simulation:
            loads[str(simulation.load_scale)] += 1
            statuses[simulation.status] += 1
            configurations.setdefault(
                simulation.plan_sha256 or sample.origin.source,
                {
                    "simulator": simulation.simulator,
                    "scenario_source": sample.origin.source,
                    "configuration": simulation.configuration,
                },
            )
            sample_issues.update(simulation.quality_flags)
        if trajectory:
            events.update(e.source_kind or e.kind for e in trajectory.events)
            length = len(trajectory.frames)
            coverage[trajectory.time_axis] += 1
            trajectories.append(
                {
                    "sample_id": sample.id,
                    "episode_id": trajectory.id,
                    "frames": length,
                    "events": len(trajectory.events),
                    "axis": trajectory.time_axis,
                    "span": trajectory.frames[-1].time_s - trajectory.frames[0].time_s,
                    "coverage_by_frame": [
                        frame_coverage(sample, frame) for frame in trajectory.frames
                    ],
                    "low_coverage_starts": [
                        start
                        for start in range(length - history + 1)
                        if (minimum_coverage or feature_coverage)
                        and not window_has_coverage(
                            sample, start, history, minimum_coverage, feature_coverage
                        )
                    ],
                }
            )
            if length < history:
                sample_issues.add("insufficient_history")
            if length < history + horizon:
                sample_issues.add("insufficient_followup")
            if episodes[trajectory.id] > 1:
                sample_issues.add("repeated_episode")
            observed_loss = trajectory.results.get("ls_total")
            if observed_loss is not None:
                loss.append({"sample_id": sample.id, "fraction": observed_loss})
                if not 0 <= observed_loss <= 1:
                    sample_issues.add("load_loss_outside_fraction_range")
        source = sample.groups.get(
            "source_group", f"{sample.origin.source}:{sample.origin.raw_id}"
        )
        if sources[source] > 1:
            sample_issues.add("repeated_physical_source")
        frames = list(trajectory.frames) if trajectory else []
        if sample.snapshot is not None:
            frames.append(sample.snapshot)
        endpoints = {
            branch.id: (branch.from_bus, branch.to_bus)
            for branch in sample.case.branches
        }
        initial_off = {d.id for d in sample.case.devices if not d.in_service}
        for frame in frames:
            status = (
                "converged"
                if frame.converged is True
                else "failed"
                if frame.converged is False
                else "unconfirmed"
            )
            convergence[status] += 1
            if frame.observed_devices == ():
                missing["frames_without_recorded_physical_state"] += 1
            missing["voltage_fields"] += sum(
                row.vm_pu is None or row.va_rad is None
                for row in frame.buses.values()
                if row.effective_kind != "Isolated"
            )
            missing["flow_fields"] += sum(
                value is None
                for row in frame.branches.values()
                for end in (row.from_end, row.to_end)
                for value in (end.p_mw, end.q_mvar)
            )
            states = sample.condition.states | frame.states

            def online(device_id):
                return (
                    states[device_id].in_service
                    if device_id in states
                    else device_id not in initial_off
                )

            if any(
                online(edge) and not all(online(node) for node in pair)
                for edge, pair in endpoints.items()
            ):
                sample_issues.add("online_branch_with_unavailable_terminal")
        if sample_issues:
            ordered = sorted(sample_issues)
            issues[sample.id] = ordered
            flags.update(ordered)
    return {
        "coverage_version": 1,
        "power_flow_eligibility": pf_status,
        "topology_count": len({topology_key(s) for s in samples}),
        "mapped_topology_count": len({mapped_topology_key(s) for s in samples}),
        "installed_structure_count": len(
            {topology_key(s, installed=True) for s in samples}
        ),
        "operating_condition_count": len(
            {(s.case.id, s.condition.id) for s in samples}
        ),
        "initial_fault_count": len(initial_faults),
        "initial_fault_distribution": _counts(initial_faults),
        "case_distribution": _counts(cases),
        "episode_distribution": _counts(episodes),
        "repeated_source_groups": {k: v for k, v in _counts(sources).items() if v > 1},
        "windows": {
            "history": history,
            "horizon": horizon,
            "feature_coverage": feature_coverage or {},
        },
        "trajectory_axes": _counts(coverage),
        "trajectories": trajectories,
        "event_count": sum(events.values()),
        "event_distribution": _counts(events),
        "state_convergence": _counts(convergence),
        "missing_physical_states": _counts(missing),
        "load_loss": loss,
        "load_scale_distribution": _counts(loads),
        "simulation_status_distribution": _counts(statuses),
        "simulation_sources": configurations,
        "issue_counts": _counts(flags),
        "sample_issues": issues,
    }

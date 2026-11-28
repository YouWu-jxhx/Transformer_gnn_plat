"""Create supervised research labels from declared episode and intervention protocols."""

from collections import defaultdict
from math import sqrt
from typing import Literal

from pydantic import Field

from .domain import (
    CriticalityEvidence,
    ExposureEstimate,
    LabelProtocol,
    NonEmptyStr,
    Record,
    Sample,
    device_state,
)
from .pf_stages import pf_fingerprint
from .task_inputs import event_quality

TRIPS = {"branch_trip", "line_trip"}


class ExposureProtocol(Record):
    id: NonEmptyStr
    distribution: NonEmptyStr
    axis: Literal["seconds", "journal_step"]
    window: float = Field(gt=0)


class InterventionPair(Record):
    baseline_id: NonEmptyStr
    intervention_id: NonEmptyStr
    branch_id: NonEmptyStr
    intervention_source: NonEmptyStr
    intervention_offset: float = Field(ge=0)


class ConsequenceProtocol(Record):
    id: NonEmptyStr
    axis: Literal["seconds", "journal_step"]
    horizon: float = Field(gt=0)
    outcome: Literal["ls_total", "cascade_size"]


def _horizon(sample, axis, width, *, terminal=False):
    trajectory = sample.trajectory
    if (
        not sample.simulation
        or not sample.simulation.states_recorded
        or not sample.simulation.terminal_available
        or event_quality(sample)
        or not trajectory
        or trajectory.time_axis != axis
    ):
        return None
    if axis == "journal_step" and width != int(width):
        raise ValueError("journal window must consist of whole steps")
    start = trajectory.frames[0].time_s
    end = start + width
    last = trajectory.terminal if terminal else trajectory.frames[-1]
    if last is None or (last.time_s != end if terminal else last.time_s < end):
        return None
    frames = tuple(frame for frame in trajectory.frames if frame.time_s <= end)
    if not terminal and frames[-1].time_s != end:
        return None
    return start, end, frames


def _wilson(hits, n):
    z = 1.959963984540054
    p = hits / n
    denom = 1 + z * z / n
    midpoint = (p + z * z / (2 * n)) / denom
    distance = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return 0.0 if hits == 0 else max(
        0.0, midpoint - distance
    ), 1.0 if hits == n else min(1.0, midpoint + distance)


def _labeled(base, task, identifier, labels, protocol, **evidence):
    fingerprint = pf_fingerprint(base.case, base.condition)
    data = base.model_dump(mode="json")
    data.update(
        id=identifier,
        snapshot=None,
        trajectory=None,
        initial_fault=None,
        simulation=None,
        power_flow_input=None,
        power_flow_origin=None,
        labels={task: labels},
        label_protocols={task: protocol.model_dump(mode="json")},
        exposure_estimates={},
        criticality_pairs={},
    )
    data.update(evidence)
    data["groups"] = {
        **base.groups,
        "source_group": f"label:{fingerprint}:{protocol.protocol}",
        "operating_condition": fingerprint,
    }
    data["groups"].pop("episode", None)
    data["groups"].pop("initial_fault", None)
    return Sample.model_validate(data)


def aggregate_susceptibility(samples, protocol: ExposureProtocol):
    """Return a canonical labeled dataset and counts of excluded trial records."""
    groups = defaultdict(list)
    exclusions = defaultdict(int)
    seen_episodes, seen_design = {}, {}
    for sample in sorted(samples, key=lambda row: row.id):
        interval = _horizon(sample, protocol.axis, protocol.window)
        if interval is None or sample.initial_fault is None:
            exclusions["incomplete_or_unverified"] += 1
            continue
        identity = pf_fingerprint(sample.case, sample.condition)
        sim, trajectory = sample.simulation, sample.trajectory
        design = (
            identity,
            sim.simulator,
            sim.plan_sha256,
            sim.seed,
            tuple(sorted(sample.initial_fault.device_ids)),
        )
        previous = seen_design.get(design) or seen_episodes.get(trajectory.id)
        if previous:
            earlier = previous.trajectory

            def event_signature(events):
                return tuple(
                    (e.kind, e.device_id, e.time_s, e.source_kind, e.parameters)
                    for e in events
                )

            if (
                earlier.frames != trajectory.frames
                or earlier.results != trajectory.results
                or event_signature(earlier.events) != event_signature(trajectory.events)
            ):
                raise ValueError(
                    "duplicate susceptibility trial has conflicting evidence"
                )
            exclusions["duplicate"] += 1
            continue
        seen_design[design] = sample
        seen_episodes[trajectory.id] = sample
        groups[identity].append((sample, interval))
    outputs = []
    for identity, trials in sorted(groups.items()):
        base = trials[0][0]
        exposure, failures = defaultdict(int), defaultdict(int)
        for sample, (start, end, frames) in trials:
            faults = set(sample.initial_fault.device_ids)
            trips = {
                event.device_id: event.time_s
                for event in reversed(sample.trajectory.events)
                if event.kind in TRIPS and start < event.time_s <= end
            }
            buses = {d.id: d for d in sample.case.buses}
            for branch in sample.case.branches:
                if branch.id in faults:
                    continue
                bus_ids = {branch.from_bus, branch.to_bus}
                if not device_state(
                    branch, sample.condition.states | frames[0].states
                ).in_service:
                    continue
                hit = trips.get(branch.id)
                eligible = all(
                    frame.observed_devices is not None
                    and ({branch.id} | bus_ids) <= set(frame.observed_devices)
                    and device_state(
                        branch, sample.condition.states | frame.states
                    ).in_service
                    and all(
                        device_state(
                            bus, sample.condition.states | frame.states
                        ).in_service
                        for bus in (buses[branch.from_bus], buses[branch.to_bus])
                    )
                    for frame in frames
                    if hit is None or frame.time_s < hit
                )
                if not eligible:
                    exclusions["censored_branch_trial"] += 1
                    continue
                exposure[branch.id] += 1
                failures[branch.id] += hit is not None
        if not exposure:
            continue
        estimates = {}
        for key, n in exposure.items():
            lower, upper = _wilson(failures[key], n)
            estimates[key] = ExposureEstimate(
                failures=failures[key], trials=n, lower=lower, upper=upper
            )
        label = LabelProtocol(
            source="gridml:exposure",
            protocol=protocol.id,
            denominator=len(trials),
            distribution=protocol.distribution,
            time_axis=protocol.axis,
            window=protocol.window,
        )
        outputs.append(
            _labeled(
                base,
                "susceptibility",
                f"susceptibility:{protocol.id}:{identity}",
                {key: row.failures / row.trials for key, row in estimates.items()},
                label,
                exposure_estimates=estimates,
            )
        )
    return tuple(outputs), dict(exclusions)


def paired_criticality(samples, pairs, protocol: ConsequenceProtocol):
    """Validate matched trials, then label signed terminal consequence differences."""
    samples = tuple(samples)
    by_id = {row.id: row for row in samples}
    if len(by_id) != len(samples):
        raise ValueError("criticality samples must have unique IDs")
    groups = defaultdict(dict)
    for pair in pairs:
        base, alternative = by_id.get(pair.baseline_id), by_id.get(pair.intervention_id)
        if not base or not alternative or base.id == alternative.id:
            raise ValueError("criticality pair needs two distinct recorded samples")
        condition = pf_fingerprint(base.case, base.condition)
        if condition != pf_fingerprint(alternative.case, alternative.condition):
            raise ValueError(
                "criticality pair operating conditions or equipment differ"
            )
        initial = (
            tuple(sorted(base.initial_fault.device_ids)) if base.initial_fault else None
        )
        if (
            initial is None
            or not alternative.initial_fault
            or initial != tuple(sorted(alternative.initial_fault.device_ids))
        ):
            raise ValueError(
                "criticality pair initial disturbances differ or are unknown"
            )
        intervals = [
            _horizon(row, protocol.axis, protocol.horizon, terminal=True)
            for row in (base, alternative)
        ]
        if not all(intervals) or base.trajectory.id == alternative.trajectory.id:
            raise ValueError(
                "criticality pair needs separate, complete outcomes with a common terminal horizon"
            )
        sims = [row.simulation for row in (base, alternative)]
        a, b = sims
        if (a.simulator, a.seed, a.case_sha256, a.configuration) != (
            b.simulator,
            b.seed,
            b.case_sha256,
            b.configuration,
        ):
            raise ValueError("criticality pair trial protocol or seed differs")
        if not pair.intervention_offset < protocol.horizon or pair.branch_id in initial:
            raise ValueError(
                "controlled intervention must be subsequent to the shared disturbance and before outcome"
            )
        branches = {branch.id: branch for branch in base.case.branches}
        if pair.branch_id not in branches:
            raise ValueError(
                "intervention device is not a branch in the common network"
            )
        for index, (row, (start, end, frames)) in enumerate(
            zip((base, alternative), intervals, strict=True)
        ):
            instant = start + pair.intervention_offset
            evidence = [
                event
                for event in row.trajectory.events
                if event.kind in TRIPS
                and event.source_kind == "controlled_intervention"
                and event.source == pair.intervention_source
                and start <= event.time_s <= end
            ]
            if (
                index == 0
                and evidence
                or index == 1
                and (
                    len(evidence) != 1
                    or (evidence[0].device_id, evidence[0].time_s)
                    != (pair.branch_id, instant)
                )
            ):
                raise ValueError(
                    "controlled intervention is not independently recorded for this pair"
                )
            histories = [frame for frame in frames if frame.time_s < instant]
            if (
                not histories
                or not device_state(
                    branches[pair.branch_id],
                    row.condition.states | histories[-1].states,
                ).in_service
            ):
                raise ValueError(
                    "target branch was not in service before the intervention"
                )
        outcomes = [
            row.trajectory.results.get(protocol.outcome) for row in (base, alternative)
        ]
        if any(
            x is None
            or x < 0
            or (protocol.outcome == "ls_total" and x > 1)
            or (protocol.outcome == "cascade_size" and x != int(x))
            for x in outcomes
        ):
            raise ValueError("missing or invalid terminal consequence")
        ratings = groups[(condition, base.id)]
        if pair.branch_id in ratings:
            raise ValueError(
                "duplicate criticality branch in the same matched baseline"
            )
        ratings[pair.branch_id] = CriticalityEvidence(
            baseline_id=base.id,
            intervention_id=alternative.id,
            baseline_outcome=outcomes[0],
            intervention_outcome=outcomes[1],
            intervention_source=pair.intervention_source,
            intervention_offset=pair.intervention_offset,
            initial_disturbance=initial,
            condition_fingerprint=condition,
        )
    result = []
    for (condition, base_id), evidence in sorted(groups.items()):
        label = LabelProtocol(
            source="gridml:paired-intervention",
            protocol=protocol.id,
            consequence=protocol.outcome,
            time_axis=protocol.axis,
            window=protocol.horizon,
        )
        result.append(
            _labeled(
                by_id[base_id],
                "criticality",
                f"criticality:{protocol.id}:{base_id}",
                {
                    key: row.intervention_outcome - row.baseline_outcome
                    for key, row in evidence.items()
                },
                label,
                criticality_pairs=evidence,
            )
        )
    return tuple(result)

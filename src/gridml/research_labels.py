"""Create supervised research labels from declared episode and intervention protocols."""

import json
from collections import defaultdict
from hashlib import sha256
from math import sqrt
from typing import Literal

from pydantic import Field, model_validator

from .domain import (
    CriticalityContext,
    CriticalityEvidence,
    ExposureEstimate,
    LabelProtocol,
    NonEmptyStr,
    Record,
    Sample,
    device_state,
)
from .pf_stages import pf_fingerprint
from .risk import TRIPS, BranchExposure, coordinate_end
from .task_inputs import event_quality, has_controlled_protocol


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
    horizon: float | None = Field(default=None, gt=0)
    outcome: Literal["ls_total", "cascade_size"]

    @model_validator(mode="after")
    def check_horizon(self):
        if self.horizon is None and self.axis != "journal_step":
            raise ValueError("seconds require a fixed terminal horizon")
        return self


def _horizon(sample, axis, width, *, terminal=False):
    trajectory = sample.trajectory
    if (
        not sample.simulation
        or not sample.simulation.states_recorded
        or (terminal and not sample.simulation.terminal_available)
        or event_quality(sample)
        or not trajectory
        or trajectory.time_axis != axis
    ):
        return None
    start = trajectory.frames[0].time_s
    last = trajectory.terminal if terminal else trajectory.frames[-1]
    if width is None:
        ledger = trajectory.event_coverage
        if (
            terminal
            and last
            and ledger
            and ledger.start <= start <= last.time_s <= ledger.end
        ):
            return start, last.time_s, trajectory.frames
        return None
    if axis == "journal_step" and width != int(width):
        raise ValueError("journal window must consist of whole steps")
    end = coordinate_end(start, width, axis)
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


def _simulation_rules(simulation):
    if simulation.simulator != "AC-CFM":
        return simulation.configuration
    configuration = simulation.configuration
    settings = configuration.get("settings", {})
    environment = configuration.get("environment", {})
    return {
        "operating_point": configuration.get("config", {}).get("operating_point"),
        "protection_model": settings.get("protection_model", "upstream"),
        "settings": {
            key: value
            for key, value in settings.items()
            if key not in {"verbose", "record_states", "protection_model"}
        },
        "solver": {
            key: value
            for key, value in environment.items()
            if key
            in {
                "upstream_commit",
                "matlab",
                "matpower",
                "solver",
                "pf_core",
                "matpower_entry_hashes",
            }
        },
    }


def _trial_seed(simulation):
    return None if simulation.simulator == "AC-CFM" else simulation.seed


def aggregate_susceptibility(samples, protocol: ExposureProtocol):
    """Return a canonical labeled dataset and counts of excluded trial records."""
    groups = defaultdict(list)
    exclusions = defaultdict(int)
    seen_episodes, seen_design = {}, {}
    protocol_by_condition = {}
    for sample in sorted(samples, key=lambda row: row.id):
        if has_controlled_protocol(sample):
            exclusions["controlled_protocol"] += 1
            continue
        interval = _horizon(sample, protocol.axis, protocol.window)
        if interval is None or sample.initial_fault is None:
            exclusions["incomplete_or_unverified"] += 1
            continue
        identity = pf_fingerprint(sample.case, sample.condition)
        sim, trajectory = sample.simulation, sample.trajectory
        physical_protocol = (
            sim.simulator,
            sim.case_sha256,
            json.dumps(_simulation_rules(sim), sort_keys=True),
        )
        if (
            protocol_by_condition.setdefault(identity, physical_protocol)
            != physical_protocol
        ):
            raise ValueError(
                "susceptibility trials at one condition use different physical rules"
            )
        design = (
            identity,
            physical_protocol,
            _trial_seed(sim),
            tuple(sorted(sample.initial_fault.device_ids)),
        )
        previous = seen_design.get(design) or seen_episodes.get(trajectory.id)
        if previous:

            def observed_window(row, window):
                start, end, frames = window
                events = [
                    e.model_dump(mode="json", exclude={"id"})
                    for e in row.trajectory.events
                    if start <= e.time_s <= end
                ]
                return [
                    frame.model_dump(mode="json", exclude={"graph_parent"})
                    for frame in frames
                ], events

            if observed_window(*previous) != observed_window(sample, interval):
                raise ValueError(
                    "duplicate susceptibility trial has conflicting evidence"
                )
            exclusions["duplicate"] += 1
            continue
        seen_design[design] = (sample, interval)
        seen_episodes[trajectory.id] = (sample, interval)
        groups[identity].append((sample, interval))
    outputs = []
    for identity, trials in sorted(groups.items()):
        base = trials[0][0]
        exposure, failures = defaultdict(int), defaultdict(int)
        for sample, (start, end, _) in trials:
            faults = set(sample.initial_fault.device_ids)
            risk = BranchExposure(sample)
            for branch in sample.case.branches:
                if branch.id in faults:
                    continue
                result = risk.label(branch, start, end, complete_ledger=True)
                if result is None:
                    exclusions["censored_branch_trial"] += 1
                    continue
                exposure[branch.id] += 1
                failures[branch.id] += int(result)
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
            denominator_scope="per_branch",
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


def _controlled(event):
    return event.source_kind == "controlled_intervention"


def accfm_intervention_pair(baseline, intervention):
    """Identify a signed, physically assessed AC-CFM pair at its native checkpoint."""
    a, b = baseline.simulation, intervention.simulation
    if (
        not a
        or not b
        or a.simulator != "AC-CFM"
        or b.simulator != "AC-CFM"
        or a.observation_version != 5
        or b.observation_version != 5
        or not baseline.trajectory
        or not intervention.trajectory
        or not a.plan_sha256
        or a.plan_sha256 != b.plan_sha256
        or a.seed != b.seed
    ):
        raise ValueError("AC-CFM intervention trials need one frozen plan and seed")
    control = a.configuration.get("intervention")
    opened = b.configuration.get("intervention")
    fields = ("branch_id", "branch_row", "generation", "checkpoint")
    if (
        not isinstance(control, dict)
        or not isinstance(opened, dict)
        or any(key not in control or control[key] != opened.get(key) for key in fields)
        or type(control.get("checkpoint")) is not int
        or control["checkpoint"] < 1
        or (control.get("mode"), opened.get("mode")) != ("control", "open")
        or (a.summary.get("intervention_status"), b.summary.get("intervention_status"))
        != ("checkpoint_reached", "applied")
    ):
        raise ValueError("AC-CFM trials lack the same recorded intervention checkpoint")
    if (
        control.get("checkpoint_matches_pf") is not True
        or opened.get("checkpoint_matches_pf") is not True
    ):
        raise ValueError(
            "AC-CFM checkpoint differs from the last same-island solved PF"
        )
    if any(
        not row.terminal_audit
        or row.terminal_audit.get("status") not in {"feasible", "deenergized"}
        or row.summary.get("has_solver_failure") is not False
        for row in (a, b)
    ):
        raise ValueError(
            "AC-CFM pair has a solver failure or unaccepted electrical terminal state"
        )
    return InterventionPair(
        baseline_id=baseline.id,
        intervention_id=intervention.id,
        branch_id=control["branch_id"],
        intervention_source="AC-CFM",
        intervention_offset=control["checkpoint"]
        + 1
        - baseline.trajectory.frames[0].time_s,
    )


def _external(event):
    return event.kind.startswith("external_") or (event.source_kind or "").startswith(
        "external_"
    )


def _history(row, frames, cutoff):
    inventory = row.case.devices
    history = []
    for frame in frames:
        if frame.time_s >= cutoff:
            break
        states = row.condition.states | frame.states
        active = {d.id for d in inventory if device_state(d, states).in_service}
        if frame.observed_devices is None or not active <= set(frame.observed_devices):
            raise ValueError(
                "incomplete observation of pre-intervention physical state"
            )
        for devices, values, names in (
            (row.case.buses, frame.buses, ("vm_pu", "va_rad", "p_mw", "q_mvar")),
            (row.case.generators, frame.generators, ("p_mw", "q_mvar")),
            (row.case.loads, frame.loads, ("p_mw", "q_mvar")),
        ):
            if any(
                d.id not in values
                or any(getattr(values[d.id], name) is None for name in names)
                for d in devices
                if d.id in active
            ):
                raise ValueError("missing pre-intervention electrical observations")
        for branch in row.case.branches:
            if branch.id in active:
                flow = frame.branches.get(branch.id)
                if not flow or any(
                    v is None
                    for end in (flow.from_end, flow.to_end)
                    for v in (end.p_mw, end.q_mvar)
                ):
                    raise ValueError("missing pre-intervention branch flows")
        record = frame.model_dump(
            mode="json",
            exclude={"graph_parent", "source", "observed_devices", "states"},
        )
        record["states"] = {
            d.id: device_state(d, states).model_dump() for d in inventory
        }
        record["observed_devices"] = sorted(frame.observed_devices)
        history.append(record)
    if not history:
        raise ValueError("missing pre-intervention state history")
    events = [
        event.model_dump(mode="json", exclude={"id"})
        for event in row.trajectory.events
        if event.time_s < cutoff
    ]
    return history, events


def paired_criticality(samples, pairs, protocol: ConsequenceProtocol):
    """Validate matched trials, then label signed terminal consequence differences."""
    samples = tuple(samples)
    by_id = {row.id: row for row in samples}
    if len(by_id) != len(samples):
        raise ValueError("criticality samples must have unique IDs")
    groups = defaultdict(dict)
    contexts = {}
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
        if protocol.horizon is None and pair != accfm_intervention_pair(
            base, alternative
        ):
            raise ValueError(
                "cascade absorption needs the confirmed AC-CFM intervention pair"
            )
        intervals = [
            _horizon(row, protocol.axis, protocol.horizon, terminal=True)
            for row in (base, alternative)
        ]
        if not all(intervals) or base.trajectory.id == alternative.trajectory.id:
            raise ValueError(
                "criticality pair needs separate, complete outcomes under the terminal protocol"
            )
        sims = [row.simulation for row in (base, alternative)]
        a, b = sims
        if (a.simulator, _trial_seed(a), a.case_sha256, _simulation_rules(a)) != (
            b.simulator,
            _trial_seed(b),
            b.case_sha256,
            _simulation_rules(b),
        ):
            raise ValueError("criticality pair trial protocol or seed differs")
        if (
            protocol.horizon is not None
            and not pair.intervention_offset < protocol.horizon
        ) or pair.branch_id in initial:
            raise ValueError(
                "controlled intervention must be subsequent to the shared disturbance and before outcome"
            )
        branches = {branch.id: branch for branch in base.case.branches}
        if pair.branch_id not in branches:
            raise ValueError(
                "intervention device is not a branch in the common network"
            )
        histories = []
        external = []
        for index, (row, (start, end, frames)) in enumerate(
            zip((base, alternative), intervals, strict=True)
        ):
            instant = coordinate_end(start, pair.intervention_offset, protocol.axis)
            evidence = [
                event
                for event in row.trajectory.events
                if _controlled(event) and start <= event.time_s <= end
            ]
            if (
                index == 0
                and evidence
                or index == 1
                and (
                    len(evidence) != 1
                    or evidence[0].kind not in TRIPS
                    or (evidence[0].device_id, evidence[0].time_s, evidence[0].source)
                    != (pair.branch_id, instant, pair.intervention_source)
                )
            ):
                raise ValueError(
                    "controlled intervention is not independently recorded for this pair"
                )
            pre = [frame for frame in frames if frame.time_s < instant]
            if not pre or not BranchExposure(row).observed_online(
                branches[pair.branch_id], len(pre) - 1
            ):
                raise ValueError(
                    "target branch was not in service before the intervention"
                )
            histories.append(_history(row, frames, instant))
            external.append(
                [
                    event.model_dump(mode="json", exclude={"id"})
                    for event in row.trajectory.events
                    if _external(event) and start <= event.time_s <= end
                ]
            )
            if index == 1:
                recorded = next(
                    (f for f in frames if f.time_s >= instant), row.trajectory.terminal
                )
                status = recorded.states.get(pair.branch_id)
                if not status or not status.present or status.in_service:
                    raise ValueError("intervened branch not confirmed out of service")
                confirmed_at = recorded.time_s - start
        if histories[0] != histories[1] or external[0] != external[1]:
            raise ValueError("intervention pair pre-history or external events differ")
        digest = sha256(
            json.dumps(histories[0], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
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
        key = (condition, base.id, pair.intervention_offset)
        ratings = groups[key]
        cutoff = coordinate_end(
            intervals[0][0], pair.intervention_offset, protocol.axis
        )
        before = next(
            frame for frame in reversed(intervals[0][2]) if frame.time_s < cutoff
        )
        contexts[key] = CriticalityContext(
            frame=before,
            axis=protocol.axis,
            intervention_offset=pair.intervention_offset,
            initial_devices=initial,
        )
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
            pre_history_sha256=digest,
            outage_confirmed_at=confirmed_at,
        )
    result = []
    for (condition, base_id, offset), evidence in sorted(groups.items()):
        label = LabelProtocol(
            source="gridml:paired-intervention",
            protocol=protocol.id,
            consequence=protocol.outcome,
            time_axis=protocol.axis,
            window=protocol.horizon,
            terminal_rule="cascade_absorption" if protocol.horizon is None else None,
        )
        result.append(
            _labeled(
                by_id[base_id],
                "criticality",
                f"criticality:{protocol.id}:{base_id}:{offset:.17g}",
                {
                    key: row.intervention_outcome - row.baseline_outcome
                    for key, row in evidence.items()
                },
                label,
                criticality_pairs=evidence,
                criticality_context=contexts[(condition, base_id, offset)],
            )
        )
    return tuple(result)

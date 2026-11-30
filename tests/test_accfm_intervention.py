import os
from pathlib import Path

import pytest
from test_research_protocols import _trial

from gridml.accfm import AcCfmAdapter
from gridml.research_labels import (
    ConsequenceProtocol,
    ExposureProtocol,
    accfm_intervention_pair,
    aggregate_susceptibility,
    paired_criticality,
)
from gridml.tasks import labels_for


def _native_sample(mode):
    opening = mode == "open"
    row = _trial(
        mode, 7, trip=opening, intervention=opening, loss=0.1 if opening else 0
    )
    event = tuple(
        e.model_copy(update={"source": "AC-CFM", "time_s": e.time_s + 1})
        for e in row.trajectory.events
    )
    first = row.trajectory.frames[0]
    history = (first, first.model_copy(update={"time_s": 1}))
    frames = (
        (
            *history,
            *(
                f.model_copy(update={"time_s": f.time_s + 1})
                for f in row.trajectory.frames[1:]
            ),
        )
        if opening
        else history
    )
    trajectory = row.trajectory.model_copy(
        update={
            "time_axis": "journal_step",
            "frames": frames,
            "terminal": frames[-1],
            "events": event,
            "event_coverage": row.trajectory.event_coverage.model_copy(
                update={"end": frames[-1].time_s, "max_observation_gap_s": None}
            ),
        }
    )
    sim = row.simulation.model_copy(
        update={
            "simulator": "AC-CFM",
            "observation_version": 5,
            "plan_sha256": "fixed-plan",
            "configuration": {
                "intervention": {
                    "mode": mode,
                    "branch_id": row.case.branches[0].id,
                    "generation": 1,
                    "branch_row": 1,
                    "checkpoint": 1,
                    "checkpoint_matches_pf": True,
                }
            },
            "summary": {
                "intervention_status": "applied" if opening else "checkpoint_reached",
                "has_solver_failure": False,
            },
            "terminal_audit": {"status": "feasible"},
        }
    )
    return row.model_copy(update={"trajectory": trajectory, "simulation": sim})


def test_native_terminal_rule_and_isolation_from_uncontrolled_tasks():
    base, treatment = _native_sample("control"), _native_sample("open")
    pair = accfm_intervention_pair(base, treatment)
    protocol = ConsequenceProtocol(
        id="journal", axis="journal_step", outcome="ls_total"
    )
    (label,) = paired_criticality([base, treatment], [pair], protocol)
    assert label.labels["criticality"][pair.branch_id] == 0.1
    assert label.label_protocols["criticality"].terminal_rule == "cascade_absorption"
    with pytest.raises(ValueError, match="separate consequence"):
        labels_for(treatment, "cascade", allow_unverified_events=True)
    samples, exclusions = aggregate_susceptibility(
        [base, treatment],
        ExposureProtocol(
            id="exposure", distribution="design", axis="journal_step", window=1
        ),
    )
    assert not samples and exclusions == {"controlled_protocol": 2}
    evidence = treatment.simulation.configuration["intervention"]
    evidence["checkpoint_matches_pf"] = False
    with pytest.raises(ValueError, match="last same-island solved PF"):
        accfm_intervention_pair(base, treatment)


def test_native_ac_cfm_archive_pair():
    path = os.environ.get("GRIDML_ACCFM_PAIR_RUNS")
    if path is None:
        pytest.skip(
            "GRIDML_ACCFM_PAIR_RUNS can point to the MATLAB leaf-load test batch"
        )
    adapter = AcCfmAdapter(60)
    base, treatment = (
        adapter.load(Path(path) / f"scenario_{index:06}")[0] for index in (1, 2)
    )
    pair = accfm_intervention_pair(base, treatment)
    specs = (("ls_total", 3 / 318), ("cascade_size", 0))
    for outcome, expected in specs:
        protocol = ConsequenceProtocol(id=outcome, axis="journal_step", outcome=outcome)
        (label,) = paired_criticality([base, treatment], [pair], protocol)
        assert label.labels["criticality"]["branch:11"] == pytest.approx(expected)

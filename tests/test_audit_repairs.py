"""Regression cases for the cross-platform research audit."""

import os
from pathlib import Path
from random import Random

import pytest
import torch
from test_research_protocols import _trial
from test_round2_exposure import make_case
from test_round3_validity import post_trial

from gridml.accfm import AcCfmAdapter, _effective_actions
from gridml.adapters import MatpowerAdapter
from gridml.experiment_data import (
    ExperimentConfig,
    experiment_model,
    model_example,
    pack_examples,
    prepare,
)
from gridml.fixtures import synthetic, two_bus
from gridml.physics import validate_ac
from gridml.research_labels import (
    ConsequenceProtocol,
    ExposureProtocol,
    InterventionPair,
    aggregate_susceptibility,
    paired_criticality,
)
from gridml.risk import BranchExposure
from gridml.task_inputs import fault_input_frame
from gridml.tasks import labels_for, task_for


def test_switch_write_and_graph_entry_use_different_coordinates():
    def event(sequence, stage, parent, detail):
        return {
            "sequence": sequence,
            "stage": stage,
            "graph_parent": parent,
            "generation": 1,
            "local_depth": 0,
            "bus_rows": [1, 2],
            "branch_rows": [1, 2],
            "gen_rows": [1],
            "detail": detail,
        }

    trip = {"type": "OL", "branch_rows": 2, "target": "after"}
    graph = event(2, "graph_node", "after", {})
    applied = event(1, "action_applied", "before", {"type": "OL", "branch_rows": 2})
    recorded = event(3, "action", "before", trip)
    assert list(_effective_actions([graph, recorded], 3, complete=True)) == [2]
    assert list(_effective_actions([applied, graph, recorded], 4, complete=True)) == [1]
    with pytest.raises(ValueError, match="matching write"):
        _effective_actions([graph, recorded], 4, complete=True)


def test_archived_line_105_trip_is_an_observed_positive():
    root = os.environ.get("GRIDML_ACCFM_ROOT")
    if not root:
        pytest.skip("Set GRIDML_ACCFM_ROOT to the upstream archive checkout")
    folder = (
        Path(root)
        / "runs/final-quality-20261126-long-r2/group-1-pilot-traced/scenario_000014"
    )
    if not folder.is_dir():
        pytest.skip("The retained IEEE118 evidence is required")
    (sample,) = AcCfmAdapter(60).load(folder)
    branch = sample.case.branches[104]
    action = next(e for e in sample.trajectory.events if e.device_id == branch.id)
    assert (action.source_kind, action.time_s) == ("OL", 18)
    assert BranchExposure(sample).label(branch, 17, 18, complete_ledger=True) == 1


def test_new_matlab_exports_round_trip():
    root = os.environ.get("GRIDML_ACCFM_V4_RUNS")
    if not root:
        pytest.skip("Set GRIDML_ACCFM_V4_RUNS to the new MATLAB validation output")
    adapter = AcCfmAdapter(60)
    (custom,) = adapter.load(Path(root) / "cases/custom/scenario_000001")
    assert custom.case.branches[9].angle_min_rad is None
    assert custom.case.branches[9].angle_max_rad is None
    (sample,) = adapter.load(Path(root) / "research/terminal-limit/scenario_000001")
    assert sample.simulation.observation_version == 4
    assert sample.simulation.terminal_audit["status"] == "infeasible"
    assert sample.simulation.summary["terminal_status"] == "infeasible"
    ols = [e for e in sample.trajectory.events if e.source_kind == "OL"]
    assert ols and all(
        sample.trajectory.frames[int(e.time_s)].stage == "action_applied" for e in ols
    )


def test_recovery_result_cannot_be_used_as_pre_protection_input():
    sample = post_trial()
    initial, solved = sample.trajectory.frames
    recovery = solved.model_copy(
        update={"stage": "before_recovery_opf", "converged": None}
    )
    result = solved.model_copy(
        update={"stage": "verification_pf", "time_s": recovery.time_s + 1}
    )
    sample = sample.model_copy(
        update={
            "trajectory": sample.trajectory.model_copy(
                update={"frames": (initial, recovery, result)}
            ),
        }
    )
    with pytest.raises(ValueError, match="no complete solved"):
        fault_input_frame(sample, "post_contingency", post_input="solved")


@pytest.mark.parametrize("attested,gap", [(False, 3), (True, 1)])
def test_missing_ledger_or_sampling_gap_cannot_establish_a_negative(attested, gap):
    sample = make_case((0, 2), attested=attested, gap=gap)
    assert not labels_for(sample, "fault_prediction", fault_window_seconds=2)[
        "fault_prediction"
    ].mask.item()


def test_duplicate_ac_cfm_trial_does_not_increase_exposure():
    sample = _trial("a", 15, trip=True)

    def provenance(path, seed):
        return sample.simulation.model_copy(
            update={
                "simulator": "AC-CFM",
                "seed": seed,
                "configuration": {
                    "config": {
                        "output_dir": path,
                        "record_states": True,
                        "operating_point": "opf",
                    },
                    "settings": {"protection_model": "research", "uvls_per_step": 0.05},
                },
            }
        )

    first = sample.model_copy(update={"simulation": provenance("old", 15)})
    second = sample.model_copy(
        update={
            "id": "b",
            "simulation": provenance("new", 200),
            "trajectory": sample.trajectory.model_copy(
                update={
                    "id": "b",
                    "frames": tuple(
                        f.model_copy(update={"graph_parent": "renamed"})
                        for f in sample.trajectory.frames
                    ),
                }
            ),
        }
    )
    rows, audit = aggregate_susceptibility(
        [first, second],
        ExposureProtocol(
            id="fixed-design", distribution="deterministic", axis="seconds", window=2
        ),
    )
    assert rows[0].exposure_estimates[sample.case.branches[0].id].trials == 1
    assert audit == {"duplicate": 1}


def test_matpower_pair_preserves_secondary_slack_dispatch_and_unbounded_limits():
    raw = {
        "version": "2",
        "baseMVA": 100,
        "bus": [
            [1, 3, 0, 0, 0, 0, 1, 1, 0, 110, 1, 1.1, 0.9],
            [2, 1, 20, 4, 0, 0, 1, 1, 0, 110, 1, 1.1, 0.9],
        ],
        "gen": [
            [1, 13, 4, 50, -50, 1, 100, 1, 100, 0],
            [1, 7, 0, 50, -50, 1, 100, 1, 100, 0],
        ],
        "branch": [
            [
                1,
                2,
                0.01,
                0.1,
                0,
                100,
                float("inf"),
                0,
                0,
                0,
                1,
                -float("inf"),
                float("inf"),
            ]
        ],
    }
    solved = {
        **raw,
        "branch": [raw["branch"][0] + [0, 0, 0, 0]],
        "gen": [list(row) for row in raw["gen"]],
        "success": 1,
    }
    solved["gen"][0][1] += 1
    adapter = MatpowerAdapter(60)
    sample = adapter.from_mapping(
        "test", raw, "input", result=solved, result_source="reference"
    )
    assert sample.condition.dispatch["gen:1"].p_mw is None
    assert sample.condition.dispatch["gen:2"].p_mw == 7
    assert sample.case.branches[0].angle_max_rad is None
    solved["gen"][1][1] += 1
    with pytest.raises(ValueError, match="fixed_generator_p"):
        adapter.from_mapping(
            "test", raw, "input", result=solved, result_source="reference"
        )


def test_snapshot_balance_does_not_attest_to_requested_dispatch():
    sample = two_bus(1, Random(7))
    pq = next(bus for bus in sample.case.buses if bus.kind == "PQ")
    schedule = sample.condition.buses[pq.id]
    condition = sample.condition.model_copy(
        update={
            "buses": {
                **sample.condition.buses,
                pq.id: schedule.model_copy(update={"p_mw": schedule.p_mw + 2}),
            }
        }
    )
    checks = {c.name: c for c in validate_ac(sample.case, condition, sample.snapshot)}
    assert checks["active_injection_mw"].passed is True
    assert checks["specified_active_injection_mw"].passed is False


def test_criticality_preserves_observed_intervention_context_for_the_model():
    base = _trial("a", 4, loss=0.25)
    treated = _trial("b", 4, trip=True, loss=0.1, intervention=True)
    branch = base.case.branches[0].id
    (sample,) = paired_criticality(
        [base, treated],
        [
            InterventionPair(
                baseline_id="a",
                intervention_id="b",
                branch_id=branch,
                intervention_source="controlled",
                intervention_offset=1,
            )
        ],
        ConsequenceProtocol(id="one", axis="seconds", horizon=2, outcome="ls_total"),
    )
    config = ExperimentConfig(
        task="criticality", model="edge_gnn", criticality_context_features=True
    )
    graph = model_example(sample, config)
    assert sample.criticality_context.frame.time_s == 0
    assert graph.data.x[0, -1] == 1
    model = experiment_model(config, task_for("criticality"))
    assert model(pack_examples([graph], config))["criticality"].shape == (1, 1)


def test_research_split_refuses_all_negative_evaluation_groups():
    samples = []
    for index in range(6):
        sample = synthetic(index, Random(index))
        trail = sample.trajectory
        frames = tuple(
            frame.model_copy(update={"states": {}}) for frame in trail.frames
        )
        samples.append(
            sample.model_copy(
                update={
                    "trajectory": trail.model_copy(
                        update={"frames": frames, "events": ()}
                    ),
                }
            )
        )
    diagnostics = {}
    cfg = ExperimentConfig(
        task="cascade", model="temporal", strategy="episode", min_event_class_groups=1
    )
    with pytest.raises(ValueError, match="insufficient verified event support"):
        prepare(samples, cfg, diagnostics=diagnostics)
    assert all(
        row["positive_scenarios"] == 0
        for row in diagnostics["event_support_by_partition"].values()
    )


def test_temporal_spatial_transformer_accepts_explicit_rating_channels():
    sample = synthetic(4, Random(5))
    cfg = ExperimentConfig(
        task="cascade",
        model="temporal",
        temporal_spatial="transformer",
        temporal_branch_ratings=True,
    )
    history = model_example(sample, cfg)
    for frame in history.frames:
        assert torch.allclose(frame.data.branch_attr[:, -2], frame.data.rate_pu)
        assert torch.equal(frame.data.branch_attr[:, -1].bool(), frame.data.rate_known)
    model = experiment_model(cfg, task_for("cascade", cfg.horizon))
    pred = model(pack_examples([history], cfg))["events"]
    assert pred.shape == (len(sample.case.branches), cfg.horizon)

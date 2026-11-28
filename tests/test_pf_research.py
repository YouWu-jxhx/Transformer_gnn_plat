import math
from random import Random

import pytest
import torch

from gridml.domain import SimulationProvenance, SwitchState, Trajectory
from gridml.experiment_outputs import physics_summary
from gridml.fixtures import two_bus
from gridml.pf_stages import pf_fingerprint, power_flow_stages
from gridml.physics import SolverTolerances, solver_report
from gridml.representations import static_graph
from gridml.splits import SplitEntry, audit_split, make_split
from gridml.tasks import PFObjective, labels_for, task_for


def test_multiple_pf_stages_skip_bad_results_and_inference_ignores_them():
    sample = two_bus(1, Random(7))
    devices = tuple(d.id for d in sample.case.devices)
    frames = []
    for gen in range(4):
        frame = sample.snapshot.model_copy(
            update={
                "time_s": gen * 2,
                "stage": "ac_pf_input",
                "converged": None,
                "generation": gen,
                "observed_devices": devices,
                "voltage_setpoints": {"slack:10": 1},
            }
        )
        result = frame.model_copy(
            update={
                "time_s": gen * 2 + 1,
                "stage": "ac_pf",
                "converged": bool(gen),
                "states": {sample.case.branches[0].id: SwitchState(in_service=False)}
                if gen == 2
                else {},
            }
        )
        frames.extend((frame, result))
    sim = SimulationProvenance(
        simulator="AC-CFM",
        schema_version=1,
        scenario_id="origin",
        seed=1,
        case_sha256="case",
        status="success",
        load_scale=1,
        states_recorded=True,
        terminal_available=True,
    )
    sample = sample.model_copy(
        update={
            "snapshot": None,
            "simulation": sim,
            "trajectory": Trajectory(
                id="episode", frames=tuple(frames), time_axis="journal_step"
            ),
        }
    )
    first, second = power_flow_stages(sample)
    assert [s.power_flow_origin.generation for s in (first, second)] == [1, 3]
    assert first.power_flow_origin.result_coordinate == 3
    assert first.power_flow_origin.converged is True
    assert (
        first.power_flow_origin.input_fingerprint
        == second.power_flow_origin.input_fingerprint
    )
    assert first.groups["episode"] == "episode"
    assert labels_for(first, "power_flow", generator_targets=True)[
        "generation"
    ].mask.all()
    inputs = power_flow_stages(sample, inference=True)
    assert len(inputs) == 4
    assert all(
        s.snapshot is None and s.power_flow_origin.result_coordinate is None
        for s in inputs
    )


def test_physical_input_dedup_keeps_transitive_episode_groups_together():
    sample = two_bus(1, Random(2))
    fingerprint = pf_fingerprint(sample.case, sample.condition)
    assert fingerprint == pf_fingerprint(
        sample.case, sample.condition.model_copy(update={"id": "new", "time_s": 99})
    )
    rows = [
        SplitEntry(id=str(i), groups={"episode": e, "pf": p, "condition": c})
        for i, (e, p, c) in enumerate(
            [
                ("E", fingerprint, "A"),
                ("E", "different", "A"),
                ("G", fingerprint, "B"),
                ("H", "H", "C"),
                ("I", "I", "D"),
                ("J", "J", "E"),
                ("K", "K", "F"),
            ]
        )
    ]
    split = make_split(
        rows,
        "group",
        group_key="condition",
        independent=("episode", "pf"),
        coalesce=True,
    )
    audit_split(rows, split, ("episode", "pf", "condition"))
    assert any(
        {"0", "1", "2"} <= set(part)
        for part in (split.train, split.validation, split.test)
    )


def test_physical_layout_and_decoding_retain_masks_and_angle_periodicity():
    sample = two_bus(1, Random(5))
    graph = static_graph(sample, physical=True)
    branch = sample.case.branches[0]
    modified = sample.model_copy(
        update={
            "case": sample.case.model_copy(
                update={
                    "buses": (
                        sample.case.buses[0].model_copy(update={"vmin_pu": 0.85}),
                        sample.case.buses[1],
                    ),
                    "branches": (branch.model_copy(update={"rate_mva": None}),),
                    "generators": (
                        sample.case.generators[0].model_copy(update={"pmax_mw": 200}),
                    ),
                }
            )
        }
    )
    second = static_graph(modified, physical=True)
    assert not torch.equal(graph.data.x, second.data.x)
    assert not torch.equal(graph.data.branch_attr, second.data.branch_attr)
    assert graph.data.rate_known.item() and not second.data.rate_known.item()
    task = task_for("power_flow", pf_objective=PFObjective())
    target = labels_for(sample, "power_flow", derive_loading=True)
    output = {
        "voltage": torch.zeros((2, 2)),
        "flow": torch.tensor([[0.3, 0.4, 0.0, 0.0]]),
    }
    decoded = task.decode(output, graph.data)
    assert decoded["loading"].item() == pytest.approx(0.5)
    assert decoded["voltage"][:, 0].min() > 0
    angle = target["voltage"].values.clone()
    angle[:, 1] += 2 * math.pi
    losses = task.channel_losses({**decoded, "voltage": angle}, target)
    assert losses["voltage.va_rad"].item() < 1e-10


def test_solver_uses_independent_units_and_missing_checks_cannot_pass():
    sample = two_bus(1, Random(5))
    generator = sample.case.generators[0].id
    actual = sample.snapshot.generators[generator]
    changed = sample.snapshot.model_copy(
        update={
            "generators": {
                generator: actual.model_copy(
                    update={"p_mw": actual.p_mw + 0.02, "q_mvar": actual.q_mvar + 0.02}
                )
            }
        }
    )

    class Solver:
        def solve(self, case, condition):
            return sample.snapshot

    checks, rows = solver_report(
        sample.case,
        sample.condition,
        changed,
        Solver(),
        tolerances=SolverTolerances(p_mw=0.03, q_mvar=0.01),
    )
    result = {c.name: c.passed for c in checks}
    assert result["solver_active_mw"] and result["solver_reactive_mvar"] is False
    assert any(
        row["entity_id"] == generator and row["field"] == "q_mvar" for row in rows
    )
    summary = physics_summary(
        [{"prediction": [{"name": "prediction_value_domain", "passed": True}]}]
    )
    assert summary["unassessed"] == 1 and summary["feasible_fraction"] is None

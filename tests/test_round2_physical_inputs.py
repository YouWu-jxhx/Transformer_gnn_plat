import math
from random import Random

import pytest

from gridml.domain import (
    EventRecord,
    Generator,
    InitialFault,
    Load,
    Power,
    SimulationProvenance,
    SwitchState,
    Trajectory,
)
from gridml.experiment_data import (
    ExperimentConfig,
    experiment_model,
    model_example,
    pack_examples,
    prepare,
)
from gridml.fixtures import synthetic, two_bus
from gridml.pf_stages import power_flow_stages
from gridml.physics_loss import PhysicsLossConfig
from gridml.task_inputs import fault_input_frame
from gridml.tasks import fit_pf_scales, labels_for, make_target, task_for


def test_physics_only_config_uses_circular_target_loss_when_supervised():
    task = task_for(
        "power_flow", physics=PhysicsLossConfig(weights={"active_balance": 0.2})
    )
    targets = {
        "voltage": make_target([(1.0, math.pi - 0.01)], 2),
        "flow": make_target([(None, None, None, None)], 4),
        "loading": make_target([(None,)], 1),
    }
    outputs = {key: y.values.clone() for key, y in targets.items()}
    outputs["voltage"][0, 1] = -math.pi + 0.01
    assert task.channel_losses(outputs, targets)[
        "voltage.va_rad"
    ].item() == pytest.approx(0.0004, abs=1e-7)
    assert task.metrics(outputs, targets)["voltage"]["by_channel"]["va_rad"][
        "mae"
    ] == pytest.approx(0.02, abs=1e-6)


def test_pf_target_scales_use_training_labels_only():
    samples = [two_bus(i, Random(i)) for i in range(12)]
    cfg = ExperimentConfig(task="power_flow", model="mlp")
    task = task_for(cfg.task)
    split, _, train, _, _ = prepare(samples, cfg)
    scales = fit_pf_scales(train(0), task.fields)
    edited = []
    for s in samples:
        if s.id not in split.train:
            buses = {
                key: value.model_copy(update={"vm_pu": value.vm_pu + 0.1})
                for key, value in s.snapshot.buses.items()
            }
            s = s.model_copy(
                update={"snapshot": s.snapshot.model_copy(update={"buses": buses})}
            )
        edited.append(s)
    after, _, new_train, _, _ = prepare(edited, cfg)
    assert after == split and fit_pf_scales(new_train(0), task.fields) == scales
    assert scales["voltage.vm_pu"] != scales["flow.pf_pu"]


def test_staged_pf_rejects_pv_switch_and_masks_free_generator_channels():
    sample = two_bus(0, Random(1))
    a, b = sample.case.buses
    pv = b.model_copy(update={"kind": "PV"})
    generators = sample.case.generators + (
        Generator(id="g-pv-a", bus=b.id),
        Generator(id="g-pv-b", bus=b.id),
    )
    case = sample.case.model_copy(update={"buses": (a, pv), "generators": generators})
    snapshot = sample.snapshot
    buses = {
        a.id: snapshot.buses[a.id].model_copy(update={"effective_kind": "Slack"}),
        b.id: snapshot.buses[b.id].model_copy(
            update={"effective_kind": "PV", "vm_pu": 1.0}
        ),
    }
    dispatch = {
        d.id: Power(p_mw=i + 2.0, q_mvar=i + 20.0) for i, d in enumerate(generators)
    }
    scope = tuple(d.id for d in case.devices)
    frame = snapshot.model_copy(
        update={
            "time_s": 1.0,
            "stage": "ac_pf_input",
            "converged": None,
            "observed_devices": scope,
            "buses": buses,
            "generators": dispatch,
            "voltage_setpoints": {a.id: 1.0, b.id: 1.0},
            "generator_voltage_setpoints": {d.id: 1.0 for d in generators},
        }
    )
    reference = frame.model_copy(
        update={"time_s": 2.0, "stage": "ac_pf", "converged": True}
    )
    simulation = SimulationProvenance(
        simulator="test",
        schema_version=1,
        scenario_id="pv",
        seed=1,
        case_sha256="pv",
        status="completed_model",
        load_scale=1,
        states_recorded=True,
        terminal_available=True,
    )
    raw = sample.model_copy(
        update={
            "case": case,
            "snapshot": None,
            "simulation": simulation,
            "trajectory": Trajectory(id="pv", frames=(frame, reference)),
        }
    )
    (view,) = power_flow_stages(raw)
    assert "g:10" not in view.condition.dispatch
    assert view.condition.dispatch == {
        d.id: Power(p_mw=dispatch[d.id].p_mw) for d in generators[1:]
    }
    assert view.snapshot.generators == dispatch
    changed = reference.model_copy(
        update={
            "buses": {
                **buses,
                b.id: buses[b.id].model_copy(update={"effective_kind": "PQ"}),
            }
        }
    )
    bad = raw.model_copy(
        update={
            "trajectory": raw.trajectory.model_copy(update={"frames": (frame, changed)})
        }
    )
    exclusions = {}
    assert not power_flow_stages(bad, exclusions=exclusions)
    assert "PV/PQ" in next(iter(exclusions.values()))
    (inferred,) = power_flow_stages(bad, inference=True)
    assert inferred.condition == view.condition


def test_post_contingency_state_includes_electrical_values_before_secondary_event():
    sample = synthetic(0, Random(3))
    a, b = sample.case.buses[:2]
    first, second = sample.case.branches[:2]
    case = sample.case.model_copy(
        update={
            "loads": (Load(id="load", bus=b.id, p_mw=7, q_mvar=3),),
            "generators": (Generator(id="gen", bus=a.id),),
        }
    )
    before = sample.trajectory.frames[0].model_copy(
        update={"stage": "pre_operating_point"}
    )
    states = {first.id: SwitchState(in_service=False)}
    after = before.model_copy(
        update={"time_s": 1.0, "stage": "after_initial", "states": states}
    )
    observed = {
        key: val.model_copy(
            update={"vm_pu": 0.94, "va_rad": -0.1, "p_mw": 12.0, "q_mvar": 8.0}
        )
        for key, val in before.buses.items()
    }
    solved = after.model_copy(
        update={
            "time_s": 2.0,
            "stage": "ac_pf",
            "converged": True,
            "observed_devices": tuple(d.id for d in case.devices),
            "buses": observed,
            "loads": {"load": Power(p_mw=11, q_mvar=7)},
            "generators": {"gen": Power(p_mw=34, q_mvar=22)},
        }
    )
    future = solved.model_copy(
        update={
            "time_s": 3.0,
            "states": {**states, second.id: SwitchState(in_service=False)},
            "buses": {
                key: val.model_copy(update={"vm_pu": 2.5})
                for key, val in observed.items()
            },
        }
    )
    events = tuple(
        EventRecord(
            id=str(t), kind="branch_trip", device_id=branch.id, time_s=t, source="test"
        )
        for t, branch in ((1.0, first), (3.0, second))
    )
    sample = sample.model_copy(
        update={
            "case": case,
            "labels": {},
            "initial_fault": InitialFault(id="initial", device_ids=(first.id,)),
            "trajectory": Trajectory(
                id="post", frames=(before, after, solved, future), events=events
            ),
        }
    )
    assert fault_input_frame(sample, "post_contingency", post_input="solved") == solved
    for arch in ("edge_gnn", "hetero"):
        config = ExperimentConfig(
            task="fault_prediction",
            model=arch,
            fault_context="post_contingency",
            fault_post_input="solved",
            fault_window_seconds=1,
        )
        graph = model_example(sample, config)
        data = graph.data.x if arch == "edge_gnn" else graph.data["bus"].x
        assert data[0, [1, 2, 5, 6]].tolist() == pytest.approx([0.12, 0.08, 0.94, -0.1])
        assert data[0, -6:-4].tolist() == pytest.approx([0.34, 0.22])
        assert experiment_model(config, task_for(config.task))(
            pack_examples([graph], config)
        )["fault_prediction"].shape[0] == len(case.branches)
    labels = labels_for(
        sample,
        "fault_prediction",
        fault_context="post_contingency",
        fault_post_input="solved",
        fault_window_seconds=1,
    )
    assert (
        labels["fault_prediction"].mask[1].item()
        and labels["fault_prediction"].values[1].item() == 1
    )
    nosolve = sample.model_copy(
        update={
            "trajectory": sample.trajectory.model_copy(
                update={"frames": (before, after, future)}
            )
        }
    )
    with pytest.raises(ValueError, match="before the next event"):
        fault_input_frame(nosolve, "post_contingency", post_input="solved")


def test_equal_physical_inputs_do_not_split_when_condition_ids_are_aliased():
    originals = [two_bus(i, Random(i)) for i in range(10)]
    reference = originals[0]
    alias = reference.model_copy(
        update={
            "id": "another-study",
            "condition": reference.condition.model_copy(
                update={"id": "alias", "time_s": 900}
            ),
            "origin": reference.origin.model_copy(update={"raw_id": "another-study"}),
            "groups": {"operating_condition": "different-name"},
        }
    )
    diag = {}
    split, *_ = prepare(
        [*originals, alias],
        ExperimentConfig(task="power_flow", model="mlp"),
        diagnostics=diag,
    )
    assert any(
        {reference.id, alias.id} <= set(part)
        for part in (split.train, split.validation, split.test)
    )
    assert diag["factor_independence"]["operating_input"]["isolated"]

import json
from pathlib import Path
from random import Random

import pytest
import torch
from pydantic import ValidationError

from gridml.adapters import MatpowerAdapter
from gridml.coverage import frame_coverage
from gridml.domain import (
    GridSnapshot,
    LabelProtocol,
    Load,
    Power,
    SimulationProvenance,
    SwitchState,
    Trajectory,
)
from gridml.experiment_data import ExperimentConfig, prepare
from gridml.fixtures import synthetic, two_bus
from gridml.models import EventEncoder, build_model
from gridml.operating import operating_topology_issue, resolve_operating
from gridml.physics import validate_ac
from gridml.physics_loss import ac_case_input, ac_residuals
from gridml.representations import (
    DYNAMIC_EDGE,
    DYNAMIC_NODE,
    EDGE_DIM,
    NODE_DIM,
    batch_histories,
    static_graph,
    temporal_graph,
)
from gridml.task_inputs import power_flow_eligibility, power_flow_view
from gridml.tasks import labels_for


def _provenance(*flags):
    return SimulationProvenance(
        simulator="AC-CFM",
        schema_version=2,
        scenario_id="interface-fixture",
        seed=1,
        case_sha256="test",
        status="completed_model",
        load_scale=1,
        states_recorded=True,
        terminal_available=False,
        quality_flags=flags,
    )


def test_pf_target_is_paired_and_input_selection_is_outcome_independent():
    sample = two_bus(0, Random(2))
    frame = sample.snapshot.model_copy(
        update={
            "time_s": 1.0,
            "stage": "ac_pf_input",
            "converged": None,
            "observed_devices": tuple(d.id for d in sample.case.devices),
            "voltage_setpoints": {sample.case.buses[0].id: 1.0},
            "graph_parent": "one",
        }
    )
    solved = frame.model_copy(
        update={"time_s": 2.0, "stage": "ac_pf", "converged": True}
    )
    sample = sample.model_copy(
        update={
            "snapshot": None,
            "simulation": _provenance(),
            "trajectory": Trajectory(
                id="pf", frames=(frame, solved), time_axis="journal_step"
            ),
        }
    )
    view = power_flow_view(sample)
    assert view.power_flow_input == 1 and view.snapshot.time_s == 2
    assert view.condition == power_flow_view(sample, use_reference=False).condition
    wrong = sample.model_copy(
        update={
            "trajectory": sample.trajectory.model_copy(
                update={
                    "frames": (
                        frame,
                        solved.model_copy(update={"graph_parent": "another"}),
                    )
                }
            )
        }
    )
    assert power_flow_eligibility(wrong)[0] == "physics_only"
    assert not labels_for(wrong, "power_flow", allow_unlabeled=True)[
        "voltage"
    ].mask.any()
    false = solved.model_copy(update={"converged": False})
    failed = sample.model_copy(
        update={
            "trajectory": sample.trajectory.model_copy(
                update={"frames": (frame, false)}
            )
        }
    )
    assert power_flow_eligibility(failed)[0] == "unsuitable"
    with pytest.raises(ValueError, match="converged"):
        labels_for(failed, "power_flow")
    pre = frame.model_copy(update={"stage": "pre_operating_point", "converged": True})
    mislabeled = sample.model_copy(update={"snapshot": pre})
    with pytest.raises(ValueError, match="converged"):
        labels_for(mislabeled, "power_flow")


def _journal(sample):
    trajectory = sample.trajectory
    times = {frame.time_s: i for i, frame in enumerate(trajectory.frames)}
    return sample.model_copy(
        update={
            "condition": sample.condition.model_copy(update={"time_s": 0}),
            "trajectory": Trajectory(
                id=trajectory.id,
                frames=tuple(
                    frame.model_copy(update={"time_s": i})
                    for i, frame in enumerate(trajectory.frames)
                ),
                events=tuple(
                    event.model_copy(update={"time_s": times[event.time_s]})
                    for event in trajectory.events
                ),
                time_axis="journal_step",
                event_coverage={"start": 0, "end": len(trajectory.frames) - 1},
            ),
            "labels": {},
        }
    )


def test_journal_steps_unknown_actions_and_partial_target_masks():
    sample = _journal(synthetic(0, Random(0)))
    with pytest.raises(ValueError, match="time axis"):
        labels_for(sample, "fault_prediction", fault_window_seconds=2)
    with pytest.raises(ValueError, match="positive integer"):
        labels_for(sample, "fault_prediction", fault_window_steps=1.5)
    fault = labels_for(sample, "fault_prediction", fault_window_steps=2)[
        "fault_prediction"
    ]
    assert fault.values.sum() == 2
    assert fault.mask.all()
    excluded = sample.model_copy(
        update={"simulation": _provenance("unmapped_protection_action:MISSING")}
    )
    with pytest.raises(ValueError, match="unmapped"):
        labels_for(excluded, "cascade")
    partial = labels_for(
        excluded,
        "cascade",
        history=2,
        horizon=4,
        partial=True,
        allow_unverified_events=True,
    )["events"]
    assert partial.mask.any() and partial.values[partial.mask].eq(1).all()
    assert not partial.mask[:, 3].any()
    with pytest.raises(ValidationError, match="nonnegative integers"):
        Trajectory(
            id="j",
            frames=(GridSnapshot(time_s=0.5, source="simulation"),),
            time_axis="journal_step",
        )
    with pytest.raises(ValidationError, match="journal positions"):
        ExperimentConfig(
            task="cascade",
            model="event_temporal",
            temporal_axis="journal_step",
            strategy="temporal",
            cutoffs=(2, 4),
        )


def test_precomputed_experiment_protocol_is_required():
    sample = synthetic(0, Random(1))
    sample = sample.model_copy(
        update={
            "origin": sample.origin.model_copy(update={"source": "field"}),
            "label_protocols": {},
        }
    )
    for task in ("susceptibility", "criticality", "fault_identification"):
        with pytest.raises(ValueError, match="need"):
            labels_for(sample, task)
    accepted = sample.model_copy(
        update={
            "label_protocols": {
                "susceptibility": LabelProtocol(
                    source="independent ensemble",
                    protocol="held-out generator sampling",
                    denominator=40,
                    denominator_scope="uniform",
                    distribution="specified fixture distribution",
                )
            }
        }
    )
    assert labels_for(accepted, "susceptibility")["susceptibility"].mask.all()


def test_temporal_model_observes_physical_payload_and_event_metadata():
    torch.manual_seed(21)
    sample = _journal(synthetic(0, Random(4)))
    initial = two_bus(0, Random(0)).snapshot
    bid, eid = sample.case.buses[0].id, sample.case.branches[0].id
    frame = sample.trajectory.frames[0]
    frame = frame.model_copy(
        update={
            "buses": {
                **frame.buses,
                bid: frame.buses[bid].model_copy(update={"p_mw": 20.0}),
            },
            "branches": {eid: next(iter(initial.branches.values()))},
        }
    )
    trajectory = sample.trajectory.model_copy(
        update={"frames": (frame, *sample.trajectory.frames[1:])}
    )
    sample = sample.model_copy(update={"trajectory": trajectory})
    history = temporal_graph(sample, 2, dynamic=True)
    assert history.frames[0].data.x[0, NODE_DIM].item() == pytest.approx(0.2)
    assert history.frames[0].data.x[0, NODE_DIM + DYNAMIC_NODE].item() == 1
    assert history.frames[0].data.branch_attr[0, EDGE_DIM + DYNAMIC_EDGE].item() == 1
    assert history.frames[0].data.branch_attr[1, EDGE_DIM + DYNAMIC_EDGE].item() == 0
    changed = history.frames[0].data.branch_attr.clone()
    changed[0, EDGE_DIM] += 1
    model = build_model(
        "event_temporal",
        node_dim=NODE_DIM + 2 * DYNAMIC_NODE,
        edge_dim=EDGE_DIM + 2 * DYNAMIC_EDGE,
        hidden=12,
        horizon=2,
    )
    original = model(batch_histories([history]))["events"]
    history.frames[0].data.branch_attr = changed
    assert not torch.allclose(model(batch_histories([history]))["events"], original)
    event = history.events[0]
    events = tuple(
        e.model_copy(update={"source_kind": "OL", "parameters": {"load_mw": 0.0}})
        if e.id == event.id
        else e
        for e in trajectory.events
    )
    scenario = sample.model_copy(
        update={"trajectory": trajectory.model_copy(update={"events": events})}
    )
    before = batch_histories([temporal_graph(sample, 2)]).events
    after = batch_histories([temporal_graph(scenario, 2)]).events
    encoder = EventEncoder(12)
    assert before.axis.tolist() == [1] and after.parameter_mask.any()
    assert not torch.allclose(encoder(before), encoder(after))


def test_sliding_split_precedes_expansion_and_keeps_censored_coordinates():
    samples = [synthetic(i, Random(i)) for i in range(10)]
    config = ExperimentConfig(
        task="cascade",
        model="event_temporal",
        strategy="episode",
        history=2,
        horizon=3,
        window_stride=1,
        partial_targets=True,
    )
    diagnostics = {}
    split, scaler, train, valid, test = prepare(
        samples, config, diagnostics=diagnostics
    )
    assert scaler.dynamic_edge_center is not None
    for name, batches in (("train", train), ("validation", valid), ("test", test)):
        windows = set()
        for batch in batches(0):
            for order in batch.order:
                assert order.sample_id in getattr(split, name)
                assert order.window_id not in windows
                windows.add(order.window_id)
                assert all(
                    t > order.input_times[-1]
                    for t in order.output_times
                    if t is not None
                )
        assert (
            len(windows)
            == diagnostics["window_counts"][name]
            == 3 * len(getattr(split, name))
        )
    assert diagnostics["factor_independence"]["episode"]["isolated"]


def test_coverage_distinguishes_missing_offline_and_absent():
    sample = _journal(synthetic(0, Random(0)))
    frame = sample.trajectory.frames[0]
    edges = sample.case.branches
    partial = frame.model_copy(
        update={
            "observed_devices": (sample.case.buses[0].id, edges[0].id),
            "states": {
                edges[1].id: SwitchState(in_service=False),
                edges[2].id: SwitchState(present=False, in_service=False),
            },
        }
    )
    report = frame_coverage(sample, partial)
    assert report["coverage"]["branch"]["fraction"] == pytest.approx(0.5)
    assert report["coverage"]["branch_flow"]["fraction"] == 0.0
    assert report["coverage"]["voltage_magnitude"]["fraction"] == pytest.approx(0.25)
    assert report["disposition"]["branch"] == {
        "absent": 1,
        "offline": 1,
        "online_unobserved": 1,
    }


def test_graph_loss_and_validation_share_device_dispatch():
    sample = two_bus(0, Random(3))
    bus = sample.case.buses[1]
    load = Load(id="meter:load", bus=bus.id)
    case = sample.case.model_copy(update={"loads": (load,)})
    expected = sample.condition.buses[bus.id]
    cond = sample.condition.model_copy(
        update={
            "buses": {
                sample.case.buses[0].id: sample.condition.buses[sample.case.buses[0].id]
            },
            "load": {load.id: Power(p_mw=-expected.p_mw)},
        }
    )
    sample = sample.model_copy(update={"case": case, "condition": cond})
    restored = resolve_operating(case, cond).buses[bus.id]
    assert restored.p_mw == expected.p_mw and restored.q_mvar is None
    raw = static_graph(sample).data.x
    context = ac_case_input(sample)
    assert raw[1, 1].item() == pytest.approx(context.pq[1, 0].item())
    assert not raw[1, 2 + 7].item() and context.pq[1, 1].isnan()
    broken = {sample.case.branches[0].id: SwitchState(in_service=False)}
    assert "Slack" in operating_topology_issue(case, broken)


def test_independent_matpower_network_limits_masks_and_phase_shift():
    path = Path(__file__).parent / "fixtures" / "matpower-network.json"
    raw = json.loads(path.read_text())
    assert raw["solver"] == "8.1"
    sample = MatpowerAdapter(60).from_mapping(
        "matpower-reference",
        raw["input"],
        "independent runpf",
        result=raw["solution"],
        result_source="MATPOWER 8.1",
    )
    checks = {
        c.name: c for c in validate_ac(sample.case, sample.condition, sample.snapshot)
    }
    for key in (
        "active_injection_mw",
        "reactive_injection_mvar",
        "terminal_flow_mw_mvar",
    ):
        assert checks[key].passed and checks[key].maximum_error < 1e-7
    assert (
        checks["island_reference_count"].count == 2
        and checks["island_reference_count"].passed
    )
    for key in ("voltage_limits_pu", "thermal_excess_mva", "generator_limits_mw_mvar"):
        assert checks[key].passed is False
    targets = labels_for(sample, "power_flow")
    voltage = targets["voltage"].values.double().clone()
    voltage[-1] = float("nan")
    voltage.requires_grad_(True)
    context = ac_case_input(sample)
    residuals = ac_residuals(
        context, voltage, targets["flow"].values, targets["loading"].values
    )
    assert not context.node_active[-1] and context.edge_active.sum() == 4
    assert residuals["terminal_flow"].numel() == 16
    assert residuals["terminal_flow"].abs().max() < 1e-5
    sum(x.square().sum() for x in residuals.values()).backward()
    assert voltage.grad.isfinite().all()

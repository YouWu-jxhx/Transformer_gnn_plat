import math
from random import Random

import pytest
import torch

from gridml.domain import (
    BusInput,
    Generator,
    InitialFault,
    LabelProtocol,
    Power,
    Shunt,
    ShuntAdmittance,
    SimulationProvenance,
    SwitchState,
    Trajectory,
)
from gridml.experiment_data import ExperimentConfig, model_example
from gridml.fixtures import synthetic, two_bus
from gridml.pf_stages import power_flow_stages
from gridml.representations import static_graph
from gridml.task_inputs import fault_input_frame, fault_input_view
from gridml.tasks import PFObjective, labels_for, task_for


def pf_trial(mode):
    s = two_bus(0, Random(1))
    a, b = s.case.buses
    case = s.case.model_copy(
        update={
            "buses": (a, b.model_copy(update={"kind": mode})),
            "generators": (*s.case.generators, Generator(id="second", bus=b.id)),
        }
    )
    frame = s.snapshot.model_copy(
        update={
            "time_s": 1.0,
            "stage": "ac_pf_input",
            "converged": None,
            "observed_devices": tuple(d.id for d in case.devices),
            "buses": {
                a.id: s.snapshot.buses[a.id],
                b.id: s.snapshot.buses[b.id].model_copy(
                    update={
                        "effective_kind": mode,
                        "vm_pu": 1.0 if mode == "PV" else 0.98,
                    }
                ),
            },
            "generators": {**s.snapshot.generators, "second": Power(p_mw=15, q_mvar=4)},
            "voltage_setpoints": {a.id: 1.0, **({b.id: 1.0} if mode == "PV" else {})},
            "generator_voltage_setpoints": {"g:10": 1.0, "second": 1.0},
        }
    )
    ref = frame.model_copy(update={"time_s": 2.0, "stage": "ac_pf", "converged": True})
    sim = SimulationProvenance(
        simulator="test",
        schema_version=1,
        scenario_id="pf",
        seed=1,
        case_sha256="pf",
        status="completed_model",
        load_scale=1,
        states_recorded=True,
        terminal_available=True,
    )
    return s.model_copy(
        update={
            "snapshot": None,
            "case": case,
            "simulation": sim,
            "trajectory": Trajectory(id="pf", frames=(frame, ref)),
        }
    )


@pytest.mark.parametrize(
    "mode,change,reason",
    [
        ("PQ", "p_mw", "fixed_bus_p"),
        ("PQ", "q_mvar", "fixed_bus_q"),
        ("PV", "p_mw", "fixed_bus_p"),
        ("PV", "voltage", "bus_voltage_setpoint"),
        ("PV", "missing_voltage", "bus_voltage_setpoint"),
        ("PV", "gen_p", "fixed_generator_p"),
        ("PQ", "gen_q", "fixed_generator_q"),
        ("PV", "gen_v", "generator_voltage_setpoint"),
    ],
)
def test_staged_pf_rejects_changed_or_missing_exogenous_input(mode, change, reason):
    s = pf_trial(mode)
    frame, ref = s.trajectory.frames
    bus = s.case.buses[1].id
    if change in {"p_mw", "q_mvar"}:
        point = ref.buses[bus]
        ref = ref.model_copy(
            update={
                "buses": {
                    **ref.buses,
                    bus: point.model_copy(update={change: getattr(point, change) + 2}),
                }
            }
        )
    elif change in {"voltage", "missing_voltage"}:
        ref = ref.model_copy(
            update={
                "voltage_setpoints": {
                    s.case.buses[0].id: 1.0,
                    **({bus: 1.03} if change == "voltage" else {}),
                }
            }
        )
    elif change == "gen_v":
        ref = ref.model_copy(
            update={"generator_voltage_setpoints": {"g:10": 1.0, "second": 1.04}}
        )
    else:
        ref = ref.model_copy(
            update={
                "generators": {
                    **ref.generators,
                    "second": Power(
                        p_mw=25 if change == "gen_p" else 15,
                        q_mvar=6 if change == "gen_q" else 4,
                    ),
                }
            }
        )
    s = s.model_copy(
        update={"trajectory": s.trajectory.model_copy(update={"frames": (frame, ref)})}
    )
    reasons = {}
    assert not power_flow_stages(s, exclusions=reasons)
    assert any(reason in item for item in reasons.values())


def test_staged_pf_allows_free_outputs_and_small_numeric_error():
    s = pf_trial("PV")
    assert len(power_flow_stages(s)) == 1
    frame, ref = s.trajectory.frames
    ref = ref.model_copy(
        update={
            "generators": {
                "g:10": Power(p_mw=99, q_mvar=-98),
                "second": Power(p_mw=15 + 1e-7, q_mvar=84),
            }
        }
    )
    s = s.model_copy(
        update={"trajectory": s.trajectory.model_copy(update={"frames": (frame, ref)})}
    )
    assert len(power_flow_stages(s)) == 1


@pytest.mark.parametrize("objective", [None, PFObjective()])
def test_pf_physical_output_has_same_domain_with_and_without_objective(objective):
    s = two_bus(0, Random(1))
    unknown = s.case.branches[0].model_copy(update={"id": "unrated", "rate_mva": None})
    case = s.case.model_copy(update={"branches": (*s.case.branches, unknown)})
    graph = static_graph(
        s.model_copy(update={"case": case}), physical=objective is not None
    )
    raw = {
        "voltage": torch.tensor([[-7.0, math.pi * 3], [0.0, math.pi * -4]]),
        "flow": torch.tensor([[0.3, 0.4, 0.7, 0.0], [1.0, 2.0, 0.0, 0.0]]),
        "loading": torch.tensor([[-3.0], [-9.0]]),
    }
    out = task_for("power_flow", pf_objective=objective).decode(raw, graph.data)
    assert (out["voltage"][:, 0] > 0).all()
    assert out["voltage"][:, 1].cos().tolist() == pytest.approx([-1.0, 1.0])
    assert graph.data.rate_known.tolist() == [True, False]
    assert out["loading"].flatten().tolist() == pytest.approx([0.7, 0.0])


def post_trial(record_shunt=True):
    s = synthetic(0, Random(4))
    bus = s.case.buses[0]
    line = s.case.branches[0]
    case = s.case.model_copy(
        update={
            "generators": (Generator(id="g", bus=bus.id, vm_set_pu=0.97),),
            "shunts": (Shunt(id="sh", bus=bus.id, g_pu=0.4, b_pu=0.5),),
        }
    )
    open_line = {line.id: SwitchState(in_service=False)}
    initial = s.trajectory.frames[0].model_copy(
        update={"time_s": 1.0, "stage": "after_initial", "states": open_line}
    )
    solved = initial.model_copy(
        update={
            "time_s": 2.0,
            "stage": "ac_pf",
            "converged": True,
            "buses": {
                key: b.model_copy(
                    update={"vm_pu": 1.04, "va_rad": 0.0, "p_mw": 3.0, "q_mvar": 1.0}
                )
                for key, b in initial.buses.items()
            },
            "observed_devices": tuple(d.id for d in case.devices),
            "generators": {"g": Power(p_mw=10, q_mvar=12)},
            "voltage_setpoints": {bus.id: 1.04},
            "generator_voltage_setpoints": {"g": 1.06},
            "shunt_admittances": {"sh": ShuntAdmittance(g_pu=0.07, b_pu=0.08)}
            if record_shunt
            else {},
        }
    )
    cond = s.condition.model_copy(
        update={
            "buses": {**s.condition.buses, bus.id: BusInput(vm_set_pu=0.98)},
            "generator_voltage_setpoints": {"g": 0.99},
        }
    )
    return s.model_copy(
        update={
            "case": case,
            "condition": cond,
            "initial_fault": InitialFault(id="contingency", device_ids=(line.id,)),
            "trajectory": Trajectory(id="post", frames=(initial, solved)),
        }
    )


def test_post_solved_overrides_controls_and_uses_observed_shunt():
    s = post_trial()
    bus = s.case.buses[0]
    solved = fault_input_view(s, "post_contingency", post_input="solved")
    assert solved.condition.buses[bus.id].vm_set_pu == 1.04
    assert solved.condition.generator_voltage_setpoints["g"] == 1.06
    cfg = ExperimentConfig(
        task="fault_prediction",
        model="hetero",
        fault_context="post_contingency",
        fault_post_input="solved",
        fault_window_seconds=1,
    )
    data = model_example(s, cfg).data
    assert data["bus"].x[0, 3].item() == pytest.approx(1.04)
    assert data["generator"].x[0, -2].item() == pytest.approx(1.06)
    assert data["shunt"].x[0, :2].tolist() == pytest.approx([0.07, 0.08])


def test_post_requires_observed_or_attested_shunt_and_preserves_topology_mode():
    s = post_trial(record_shunt=False)
    with pytest.raises(ValueError, match="shunt"):
        fault_input_frame(s, "post_contingency", post_input="solved")
    assert (
        fault_input_view(s, "post_contingency").condition.generator_voltage_setpoints[
            "g"
        ]
        == 0.99
    )


def test_external_susceptibility_global_count_needs_explicit_scope():
    s = two_bus(0, Random(1))
    key = s.case.branches[0].id
    protocol = LabelProtocol(
        source="ledger",
        protocol="register",
        denominator=30,
        distribution="uniform disturbance",
    )
    s = s.model_copy(
        update={
            "labels": {"susceptibility": {key: 0.5}},
            "label_protocols": {"susceptibility": protocol},
        }
    )
    with pytest.raises(ValueError, match="exposure denominator"):
        labels_for(s, "susceptibility")


def test_post_static_shunt_attestation_and_missing_generator_controls():
    s = post_trial(False)
    initial, frame = s.trajectory.frames
    frame = frame.model_copy(
        update={
            "static_shunts": ("sh",),
            "voltage_setpoints": {},
            "generator_voltage_setpoints": {},
        }
    )
    s = s.model_copy(
        update={
            "trajectory": s.trajectory.model_copy(update={"frames": (initial, frame)})
        }
    )
    assert fault_input_frame(s, "post_contingency", post_input="solved") == frame
    cfg = ExperimentConfig(
        task="fault_prediction",
        model="hetero",
        fault_context="post_contingency",
        fault_post_input="solved",
        fault_window_seconds=1,
    )
    data = model_example(s, cfg).data
    assert data["bus"].x[0, 3].item() == 0.0 and not data["bus"].x[0, 10].item()
    assert data["generator"].x[0, -2:].tolist() == [0.0, 0.0]
    assert data["shunt"].x[0, :2].tolist() == pytest.approx([0.4, 0.5])


def test_susceptibility_weights_and_weighted_metrics_match_observed_exposure():
    from gridml.domain import ExposureEstimate

    s = two_bus(0, Random(1))
    edge = s.case.branches[0]
    case = s.case.model_copy(
        update={"branches": (edge, edge.model_copy(update={"id": "parallel"}))}
    )
    labels = {"susceptibility": {edge.id: 0.5, "parallel": 1.0}}
    protocol = LabelProtocol(
        source="ledger",
        protocol="register",
        denominator_scope="per_branch",
        distribution="declared disturbances",
    )
    s = s.model_copy(
        update={
            "case": case,
            "labels": labels,
            "label_protocols": {"susceptibility": protocol},
            "exposure_estimates": {
                edge.id: ExposureEstimate(failures=1, trials=2, lower=0, upper=1),
                "parallel": ExposureEstimate(failures=8, trials=8, lower=0, upper=1),
            },
        }
    )
    targets = labels_for(s, "susceptibility")
    assert targets["susceptibility"].weight.flatten().tolist() == [2, 8]
    task = task_for("susceptibility")
    x = {"susceptibility": torch.zeros((2, 1))}
    stats = task.metrics(x, targets)["susceptibility"]
    assert stats["mae"] == pytest.approx(0.25)
    assert stats["exposure_weighted_regression"]["mae"] == pytest.approx(0.4)
    assert stats["exposure_weight_sum"] == 10
    s = s.model_copy(
        update={
            "exposure_estimates": {},
            "label_protocols": {
                "susceptibility": LabelProtocol(
                    source="ledger",
                    protocol="register",
                    denominator_scope="uniform",
                    denominator=30,
                    distribution="declared disturbances",
                )
            },
        }
    )
    assert labels_for(s, "susceptibility")[
        "susceptibility"
    ].weight.flatten().tolist() == [30, 30]


@pytest.mark.parametrize("count", [0, -1, True, None])
def test_invalid_uniform_exposure_denominator_rejected(count):
    with pytest.raises(ValueError):
        LabelProtocol(
            source="ledger",
            protocol="register",
            denominator_scope="uniform",
            denominator=count,
        )


@pytest.mark.parametrize("arch,objective", [("mlp", None), ("hetero", PFObjective())])
def test_pf_decoding_train_evaluate_resume_and_unrated_export(
    tmp_path, arch, objective
):
    from gridml.data import DatasetStore
    from gridml.experiments import run
    from gridml.inference import infer

    samples = []
    for i in range(10):
        s = two_bus(i, Random(i))
        if i == 0:
            branch = s.case.branches[0].model_copy(update={"rate_mva": None})
            s = s.model_copy(
                update={"case": s.case.model_copy(update={"branches": (branch,)})}
            )
        samples.append(s)
    store = DatasetStore(tmp_path)
    dataset = store.save(samples)
    cfg = ExperimentConfig(
        task="power_flow",
        model=arch,
        epochs=1,
        hidden=8,
        pf_objective=objective,
        physical_features=objective is not None,
    )
    path, report = run(tmp_path, dataset, cfg)
    _, resumed = run(tmp_path, dataset, cfg, run_id=path.name, resume=True)
    assert report["test_metrics"] == resumed["test_metrics"]
    rows = list(infer(tmp_path, dataset, path / "best.pt"))
    by_key = {
        (r["sample_id"], r["channel"]): r for r in rows if r["entity_level"] == "edge"
    }
    for s in samples:
        result = by_key[s.id, "loading_fraction"]
        if s.case.branches[0].rate_mva is None:
            assert not result["eligible"] and result["prediction"] is None
        else:
            flows = [
                by_key[s.id, k]["prediction"]
                for k in ("pf_pu", "qf_pu", "pt_pu", "qt_pu")
            ]
            assert result["prediction"] == pytest.approx(
                max(math.hypot(*flows[:2]), math.hypot(*flows[2:]))
            )
    assert all(row["prediction"] > 0 for row in rows if row["channel"] == "vm_pu")

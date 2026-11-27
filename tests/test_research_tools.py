import json
from random import Random

import pytest
import torch

from gridml.data import DatasetStore
from gridml.domain import Load, SwitchState
from gridml.experiment_data import ExperimentConfig
from gridml.experiments import run
from gridml.fixtures import synthetic, two_bus
from gridml.interpretability import LayerProbe, load_activations, paired_intervention
from gridml.models import build_model
from gridml.physics_loss import PhysicsLossConfig, ac_case_input, ac_residuals
from gridml.representations import (
    EDGE_DIM,
    GLOBAL_DIM,
    NODE_DIM,
    batch_graphs,
    static_graph,
)
from gridml.tasks import labels_for


def test_ac_residuals_match_independent_analytic_case_and_mask():
    sample = two_bus(1, Random(2))
    targets = labels_for(sample, "power_flow")
    voltage = targets["voltage"].values.double().requires_grad_(True)
    flow = targets["flow"].values
    loading = targets["loading"].values
    residuals = ac_residuals(ac_case_input(sample), voltage, flow, loading)
    assert residuals["active_balance"].abs().max() < 1e-6
    assert residuals["reactive_balance"].abs().max() < 1e-6
    assert residuals["terminal_flow"].abs().max() < 1e-6
    assert residuals["thermal_bounds"].item() == 0.0
    with torch.no_grad():
        voltage[1, 0] = 0.7
    bad = ac_residuals(ac_case_input(sample), voltage, flow, loading)
    assert bad["voltage_bounds"].max() > 0.1
    bad["active_balance"].square().sum().backward()
    assert voltage.grad.isfinite().all() and voltage.grad.abs().sum() > 0
    branch_id = sample.case.branches[0].id
    offline = sample.model_copy(
        update={
            "condition": sample.condition.model_copy(
                update={"states": {branch_id: SwitchState(in_service=False)}}
            )
        }
    )
    turned_off = ac_residuals(ac_case_input(offline), voltage, flow, loading)
    assert turned_off["terminal_flow"].numel() == 0
    assert turned_off["thermal_bounds"].numel() == 0
    no_reference = sample.model_copy(
        update={"snapshot": sample.snapshot.model_copy(update={"converged": False})}
    )
    with pytest.raises(ValueError, match="nonconverged"):
        ac_case_input(no_reference)
    gen = sample.case.generators[0].model_copy(update={"pmax_mw": 0.0})
    load = Load(id="zero_slack_load", bus=gen.bus, p_mw=0, q_mvar=0)
    constrained = sample.model_copy(
        update={
            "case": sample.case.model_copy(
                update={"generators": (gen,), "loads": (load,)}
            )
        }
    )
    assert (
        ac_residuals(
            ac_case_input(constrained), targets["voltage"].values, flow, loading
        )["generator_p_bounds"].item()
        > 0.0
    )


def test_physics_only_trains_unlabeled_and_reports_coverage(tmp_path):
    samples = [
        two_bus(i, Random(i)).model_copy(update={"snapshot": None}) for i in range(9)
    ]
    version = DatasetStore(tmp_path).save(samples)
    config = ExperimentConfig(
        task="power_flow",
        model="edge_gnn",
        epochs=2,
        physics=PhysicsLossConfig(
            supervised=0,
            weights={
                "active_balance": 0.2,
                "reactive_balance": 0.2,
                "voltage_bounds": 1.0,
                "terminal_flow": 0.2,
                "voltage_setpoint": 0.2,
            },
        ),
    )
    directory, report = run(tmp_path, version, config)
    assert report["test_metrics"]["voltage"]["n"] == 0
    assert report["loss_components"]["supervised"] == 0.0
    assert report["loss_components"]["active_balance"]["count"] > 0
    assert report["physical_feasibility"]["samples"] > 0
    assert report["independent_solver_comparison"] is None
    predictions = json.loads((directory / "predictions.json").read_text())
    assert any(row["prediction"] is not None for row in predictions)
    assert all(row["target"] is None for row in predictions)


def test_probe_regression_dense_attention_and_metadata(tmp_path):
    samples = [two_bus(i, Random(i)) for i in range(10)]
    version = DatasetStore(tmp_path).save(samples)
    config = ExperimentConfig.model_validate(
        {
            "task": "power_flow",
            "model": "transformer",
            "epochs": 1,
            "batch_size": 3,
            "probes": {
                "epochs": 3,
                "widths": [None, 4],
                "layers": [
                    {
                        "layer": "spatial.encoder",
                        "level": "node",
                        "targets": [{"field": "voltage", "channel": "vm_pu"}],
                    },
                    {
                        "layer": "spatial.attention",
                        "level": "node",
                        "layout": "tuple_dense_nodes",
                        "targets": [{"field": "voltage", "channel": "va_rad"}],
                    },
                ],
            },
        }
    )
    directory, report = run(tmp_path, version, config)
    probes = json.loads((directory / report["probes"]).read_text())
    assert len(probes["probes"]) == 4 and probes["linear_cka"] > 0
    assert all(
        not p["classification"] and not set(p["train_ids"]) & set(p["test_ids"])
        for p in probes["probes"]
    )
    rows = load_activations(directory / "activations.npz")
    assert {row.partition for row in rows} == {"test", "train"}
    assert all(row.targets and len(row.rows) == len(row.tensor) for row in rows)


def test_temporal_probe_maps_events_and_gru_times(tmp_path):
    samples = [synthetic(i, Random(i)) for i in range(10)]
    version = DatasetStore(tmp_path).save(samples)
    config = ExperimentConfig.model_validate(
        {
            "task": "cascade",
            "model": "event_temporal",
            "epochs": 1,
            "strategy": "episode",
            "probes": {
                "epochs": 3,
                "widths": [None],
                "layers": [
                    {
                        "layer": "event_encoder",
                        "level": "event",
                        "targets": [{"field": "event", "channel": "offset"}],
                    },
                    {
                        "layer": "temporal",
                        "level": "edge",
                        "per_frame": True,
                        "targets": [
                            {
                                "field": "events",
                                "channel": "step_1",
                                "classification": True,
                            }
                        ],
                    },
                    {"layer": "spatial.spatial", "level": "node", "per_frame": True},
                ],
            },
        }
    )
    directory, _ = run(tmp_path, version, config)
    records = load_activations(directory / "activations.npz")
    assert {r.frame for r in records if r.layer == "temporal"} == {0, 1}
    assert all(
        row.device_id and row.coordinate is not None
        for r in records
        if r.level == "event"
        for row in r.rows
    )


def test_paired_intervention_patches_only_matching_rows_and_removes_hook():
    torch.manual_seed(9)
    a, b = (static_graph(two_bus(i, Random(i))) for i in (1, 2))
    model = build_model(
        "mlp",
        node_dim=NODE_DIM,
        edge_dim=EDGE_DIM,
        global_dim=GLOBAL_DIM,
        hidden=16,
        fields={"voltage": ("node", 1)},
    ).eval()
    inputs = batch_graphs([b])
    baseline = model(inputs)["voltage"].detach()
    spec = LayerProbe(layer="spatial.encoder", level="node")
    summary = paired_intervention(
        model,
        spec,
        batch_graphs([a]),
        inputs,
        a.order,
        b.order,
        entity_ids=("load:40",),
    )
    assert summary["changed_at_patch"] == ["load:40"]
    assert summary["output_differences"]["voltage"]["changed_output_rows"] == 1
    assert torch.equal(model(inputs)["voltage"], baseline)
    assert not model.spatial.encoder._forward_hooks

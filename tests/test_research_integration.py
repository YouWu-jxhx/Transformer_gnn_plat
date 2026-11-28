import json
from random import Random

import pytest
import torch

from gridml.coverage import window_has_coverage
from gridml.data import DatasetStore
from gridml.dataset_audit import topology_key
from gridml.domain import EventRecord, Generator, InitialFault
from gridml.experiment_data import (
    ExperimentConfig,
    experiment_model,
    model_example,
    pack_examples,
)
from gridml.experiments import run
from gridml.fixtures import synthetic, two_bus
from gridml.inference import infer
from gridml.interpretability import load_activations
from gridml.physics_loss import ac_case_input, ac_residuals
from gridml.tasks import labels_for, task_for


def test_staged_physical_config_runs_generator_training_and_checkpoint_inference(
    tmp_path,
):
    samples = [two_bus(i, Random(i)) for i in range(12)]
    cfg = ExperimentConfig(
        task="power_flow",
        model="hetero",
        pf_mode="stages",
        physical_features=True,
        pf_objective={"generators": True},
        physics={"weights": {"active_balance": 0.1, "generator_p_bounds": 0.1}},
        epochs=1,
        hidden=8,
        batch_size=3,
    )
    source = DatasetStore(tmp_path)
    version = source.save(samples)
    directory, report = run(tmp_path, version, cfg)
    assert set(report["target_scales"]) >= {"voltage.va_rad", "generation.pg_pu"}
    assert report["test_metrics"]["generation"]["n"] > 0
    assert report["loss_components"]["generator_p_bounds"]["count"] > 0
    assert report["split_diagnostics"]["factor_independence"]["pf_input"]["isolated"]
    unlabeled = source.save(s.model_copy(update={"snapshot": None}) for s in samples)
    rows = list(infer(tmp_path, unlabeled, directory / "best.pt"))
    assert len([row for row in rows if row["entity_level"] == "generator"]) == 24
    assert all(row["prediction"] is not None for row in rows if row["eligible"])
    assert all(row["prediction"] > 0 for row in rows if row["channel"] == "vm_pu")


def test_device_generation_bounds_use_each_generator_independently():
    sample = two_bus(1, Random(3))
    labels = labels_for(sample, "power_flow", generator_targets=True)
    gen = torch.tensor([[3.0, 0.0]], requires_grad=True)
    result = ac_residuals(
        ac_case_input(sample),
        *(labels[k].values for k in ("voltage", "flow", "loading")),
        gen,
    )
    assert result["generator_p_bounds"].tolist() == pytest.approx([0.0, 2.0])
    result["generator_p_bounds"].square().sum().backward()
    assert gen.grad[0, 0] > 0


def test_temporal_edge_encoder_and_inventory_device_identity():
    sample = synthetic(1, Random(4))
    bus = sample.case.buses[0].id
    generators = (
        Generator(id="gen-a", bus=bus, pmax_mw=30),
        Generator(id="gen-b", bus=bus, pmax_mw=55),
    )
    frames = sample.trajectory.frames
    events = tuple(
        EventRecord(
            id=f"evt-{i}",
            kind="generator_trip",
            device_id=g.id,
            time_s=frames[1].time_s,
            source="synthetic",
        )
        for i, g in enumerate(generators)
    )
    sample = sample.model_copy(
        update={
            "case": sample.case.model_copy(update={"generators": generators}),
            "trajectory": sample.trajectory.model_copy(update={"events": events}),
        }
    )
    cfg = ExperimentConfig(
        task="cascade",
        model="event_temporal",
        temporal_spatial="edge_gnn",
        event_device_features=True,
    )
    batch = pack_examples([model_example(sample, cfg)], cfg)
    assert batch.events.records[0][0].device_id != batch.events.records[0][1].device_id
    assert not torch.equal(*batch.events.device_features.unbind())
    model = experiment_model(cfg, task_for("cascade"))
    assert not torch.equal(*model.event_encoder(batch.events).detach().unbind())
    assert model(batch)["events"].shape == (len(sample.case.branches), cfg.horizon)
    assert not window_has_coverage(sample, 0, 2, 0.0, {"generator_output": 0.95})
    assert window_has_coverage(sample, 0, 2, 0.0)


def test_topology_signatures_preserve_parallel_edges_and_ignore_numbering():
    s = two_bus(1, Random(3))
    case = s.case
    a, b = case.buses
    e = case.branches[0]
    changed = case.model_copy(
        update={
            "id": "alias",
            "buses": (
                b.model_copy(update={"id": "500"}),
                a.model_copy(update={"id": "700"}),
            ),
            "branches": (
                e.model_copy(update={"id": "new", "from_bus": "500", "to_bus": "700"}),
            ),
        }
    )
    same = s.model_copy(update={"case": changed})
    assert topology_key(s) == topology_key(same)
    extra = e.model_copy(update={"id": "parallel"})
    duplicate = s.model_copy(
        update={"case": case.model_copy(update={"branches": (e, extra)})}
    )
    assert topology_key(s) != topology_key(duplicate)
    opened = s.model_copy(
        update={
            "case": case.model_copy(
                update={"branches": (e.model_copy(update={"in_service": False}),)}
            )
        }
    )
    assert topology_key(s) != topology_key(opened)
    assert topology_key(s, installed=True) == topology_key(opened, installed=True)


def test_pre_and_post_contingency_use_different_spans_and_forecast_secondary_only():
    sample = synthetic(1, Random(9))
    trail = sample.trajectory
    first_event, secondary, *_ = trail.events
    original = InitialFault(id="known", device_ids=(first_event.device_id,))
    marked = (
        trail.frames[0].model_copy(update={"stage": "pre_operating_point"}),
        trail.frames[1].model_copy(update={"stage": "after_initial"}),
        *trail.frames[2:],
    )
    data = sample.model_copy(
        update={
            "trajectory": trail.model_copy(update={"frames": marked}),
            "initial_fault": original,
            "labels": {},
        }
    )
    pre = labels_for(
        data,
        "fault_prediction",
        fault_window_seconds=1.6,
        fault_context="pre_contingency",
    )["fault_prediction"]
    post = labels_for(
        data,
        "fault_prediction",
        fault_window_seconds=1.6,
        fault_context="post_contingency",
    )["fault_prediction"]
    index = {e.id: i for i, e in enumerate(data.case.branches)}
    assert (
        not pre.mask[index[first_event.device_id]]
        and not post.mask[index[first_event.device_id]]
    )
    assert (
        pre.values[index[secondary.device_id]]
        == 0
        < post.values[index[secondary.device_id]]
    )


def test_probe_width_is_only_selected_on_validation(tmp_path):
    samples = [two_bus(i, Random(i)) for i in range(12)]
    version = DatasetStore(tmp_path).save(samples)
    cfg = ExperimentConfig(
        task="power_flow",
        model="mlp",
        epochs=1,
        hidden=8,
        probes={
            "epochs": 2,
            "widths": [None, 4],
            "layers": [
                {
                    "layer": "spatial.encoder",
                    "level": "node",
                    "targets": [{"field": "voltage", "channel": "vm_pu"}],
                }
            ],
        },
    )
    directory, run_report = run(tmp_path, version, cfg)
    report = json.loads((directory / "probes.json").read_text(encoding="utf-8"))
    (winner,) = [row for row in report["probes"] if row["selected"]]
    (rejected,) = [row for row in report["probes"] if not row["selected"]]
    assert (
        winner["validation_metrics"]["rmse"] <= rejected["validation_metrics"]["rmse"]
    )
    assert set(winner["test_ids"]) == set(run_report["split"]["test"])
    assert set(winner["validation_ids"]) == set(run_report["split"]["validation"])
    assert rejected["metrics"] is None and rejected["test_ids"] == []
    assert {
        r.partition
        for r in load_activations(directory / report["validation_activations"])
    } == {"validation"}


def test_legacy_event_checkpoint_infers_but_cannot_resume_with_changed_exposure(
    tmp_path,
):
    samples = [synthetic(i, Random(i)) for i in range(8)]
    dataset = DatasetStore(tmp_path).save(samples)
    cfg = ExperimentConfig(task="cascade", model="temporal", epochs=1, hidden=8)
    folder, _ = run(tmp_path, dataset, cfg, run_id="old-targets")
    for filename in ("last.pt", "best.pt"):
        path = folder / filename
        legacy = torch.load(path, weights_only=True)
        del legacy["context"]["target_contract"]
        torch.save(legacy, path)
    assert list(infer(tmp_path, dataset, folder / "best.pt"))
    cfg = cfg.model_copy(update={"epochs": 2})
    with pytest.raises(ValueError, match="training target contract differs"):
        run(
            tmp_path,
            dataset,
            cfg,
            run_id="old-targets",
            resume=True,
            allow_source_change=True,
        )

from dataclasses import replace
from random import Random

import pytest
import torch

from gridml.data import DatasetStore
from gridml.domain import EventRecord, Generator
from gridml.experiment_data import ExperimentConfig
from gridml.experiments import run
from gridml.fixtures import synthetic, two_bus
from gridml.inference import infer
from gridml.models import build_model
from gridml.representations import (
    EDGE_DIM,
    GLOBAL_DIM,
    NODE_DIM,
    batch_graphs,
    batch_histories,
    static_graph,
    temporal_graph,
)


def test_attributes_affect_node_messages_without_using_edge_decoder():
    torch.manual_seed(19)
    a = batch_graphs([static_graph(synthetic(1, Random(1)))])
    b = a.clone()
    b.branch_attr[:, 1] += 0.5
    assert torch.equal(a.edge_index, b.edge_index) and torch.equal(a.x, b.x)
    for kind in ("edge_gnn", "graphsage"):
        model = build_model(
            kind,
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            global_dim=GLOBAL_DIM,
            hidden=16,
            fields={"v": ("node", 1)},
        )
        a.branch_attr.requires_grad_(True)
        original = model(a)["v"]
        altered = model(b)["v"]
        if kind == "edge_gnn":
            assert not torch.allclose(original, altered)
            original.square().mean().backward()
            assert a.branch_attr.grad[:, :5].abs().sum() > 0
        else:
            assert torch.equal(original, altered)


def test_event_cutoff_device_offsets_and_gradients():
    torch.manual_seed(7)
    a = synthetic(1, Random(3))
    b = synthetic(3, Random(8))
    generator = Generator(id="g:extra", bus=b.case.buses[0].id)
    trip = EventRecord(
        id="g:event",
        kind="generator_trip",
        device_id=generator.id,
        time_s=b.trajectory.frames[0].time_s + 0.2,
        source="test",
    )
    b = b.model_copy(
        update={
            "case": b.case.model_copy(update={"generators": (generator,)}),
            "trajectory": b.trajectory.model_copy(
                update={"events": (trip, *b.trajectory.events)}
            ),
        }
    )
    ah, bh = temporal_graph(a, 2), temporal_graph(b, 2)
    mixed = batch_histories([ah, bh])
    assert mixed.events.sample_index.tolist() == [0, 1, 1]
    assert mixed.events.frame_index.tolist() == [1, 1, 1]
    assert mixed.events.node_events[:, 2].tolist() == [1, len(a.case.buses)]
    assert mixed.events.branch_events[1, 1] == (
        len(a.case.branches) + bh.devices[bh.events[1].device_id].branch
    )
    assert mixed.events.offset_s[1].item() == pytest.approx(-0.6)
    with pytest.raises(ValueError, match="outside"):
        batch_histories([replace(bh, events=b.trajectory.events)])
    model = build_model(
        "event_temporal", node_dim=NODE_DIM, edge_dim=EDGE_DIM, hidden=16, horizon=2
    )
    baseline = model(mixed)["events"]
    baseline.square().mean().backward()
    assert model.event_encoder.kind.weight.grad.abs().sum() > 0
    altered = b.model_copy(
        update={
            "trajectory": b.trajectory.model_copy(
                update={
                    "events": (
                        *b.trajectory.events[:2],
                        b.trajectory.events[2].model_copy(
                            update={"kind": "protection"}
                        ),
                        *b.trajectory.events[3:],
                    )
                }
            ),
        }
    )
    later_change = batch_histories([ah, temporal_graph(altered, 2)])
    assert later_change.events.records == mixed.events.records
    assert torch.equal(model(later_change)["events"], baseline)
    historical_change = batch_histories([ah, replace(bh, events=bh.events[1:])])
    pred = model(historical_change)["events"]
    edges = len(a.case.branches)
    assert torch.equal(pred[:edges], baseline[:edges])
    assert not torch.allclose(pred[edges:], baseline[edges:])
    empty = batch_histories([replace(ah, events=()), replace(bh, events=())])
    assert model(empty)["events"].shape == baseline.shape


@pytest.mark.parametrize(
    ("model", "task", "fixture"),
    [
        ("edge_gnn", "power_flow", two_bus),
        ("event_temporal", "cascade", synthetic),
    ],
)
def test_train_resume_and_infer(tmp_path, model, task, fixture):
    samples = [fixture(i, Random(i)) for i in range(9)]
    store = DatasetStore(tmp_path)
    version = store.save(samples)
    config = ExperimentConfig(
        task=task,
        model=model,
        epochs=1,
        batch_size=3,
        strategy="episode" if task == "cascade" else "random",
    )
    path, report = run(tmp_path, version, config, run_id="electrical")
    assert report["global_step"] >= 1
    path, report = run(
        tmp_path,
        version,
        config.model_copy(update={"epochs": 2}),
        run_id="electrical",
        resume=True,
    )
    assert report["started_from_epoch"] == 1 and report["completed_epoch"] == 2
    if task == "cascade":
        samples = [
            s.model_copy(
                update={
                    "trajectory": s.trajectory.model_copy(
                        update={
                            "frames": s.trajectory.frames[:2],
                            "events": s.trajectory.events[:1],
                            "event_coverage": None,
                        }
                    )
                }
            )
            for s in samples
        ]
    else:
        samples = [s.model_copy(update={"snapshot": None}) for s in samples]
    rows = list(infer(tmp_path, store.save(samples), path / "best.pt"))
    assert rows and {row["sample_id"] for row in rows} == {s.id for s in samples}

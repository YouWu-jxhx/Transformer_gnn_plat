from random import Random

import pytest
import torch
from torch_geometric.data import Batch as PyGBatch

from gridml.domain import Measurement, MeasurementSet, SwitchState
from gridml.fixtures import synthetic, two_bus
from gridml.models import build_model
from gridml.representations import (
    EDGE_DIM,
    GLOBAL_DIM,
    NODE_DIM,
    Standardizer,
    batch_graphs,
    batch_histories,
    heterogeneous_graph,
    static_graph,
    temporal_graph,
)
from gridml.tasks import labels_for


def test_batch_ids_parallel_and_heterogeneous():
    samples = [synthetic(i, Random(i + 1)) for i in (1, 3)]
    graphs = [static_graph(sample) for sample in samples]
    batch = batch_graphs(graphs)
    assert batch.branch_index.size(1) == sum(
        len(sample.case.branches) for sample in samples
    )
    assert torch.equal(
        batch.arc_branch_index,
        torch.arange(batch.branch_index.size(1)).repeat_interleave(2),
    )
    assert set(graphs[0].order.edge_ids) == {b.id for b in samples[0].case.branches}
    first_nodes = len(samples[0].case.buses)
    first_edges = len(samples[0].case.branches)
    assert torch.equal(
        batch.branch_index[:, first_edges:], graphs[1].data.branch_index + first_nodes
    )
    assert torch.equal(batch.branch_index[:, 0], batch.branch_index[:, first_edges - 1])
    het = [heterogeneous_graph(sample) for sample in samples]
    assert het[0][1]["branch"][-1] == "line:parallel"
    assert PyGBatch.from_data_list([graph for graph, _ in het])["bus"].num_nodes == sum(
        len(x.case.buses) for x in samples
    )


def test_cutoff_missing_and_train_only():
    sample = synthetic(0, Random(11))
    bid = sample.case.buses[0].id
    measurements = MeasurementSet(
        records=(
            Measurement(
                device_id=bid, variable="vm", unit="pu", time_s=0, source="s", value=0
            ),
            Measurement(
                device_id=bid, variable="vm", unit="pu", time_s=10, source="s", value=99
            ),
        )
    )
    sample = sample.model_copy(update={"measurements": measurements})
    graph = static_graph(sample, observation=("vm", "pu"), cutoff=0)
    assert graph.data.x[0, -2:].tolist() == [0, 1]
    assert graph.data.x[1, -2:].tolist() == [0, 0]
    training = static_graph(two_bus(0, Random(1)))
    scaler = Standardizer.fit([training])
    before = scaler.parameters()
    scaler.transform(graph)
    assert scaler.parameters() == before


def test_temporal_input_has_no_future_data():
    sample = synthetic(0, Random(5))
    original = temporal_graph(sample, 2)
    frames = sample.trajectory.frames
    latest = frames[2].model_copy(update={"buses": {}, "states": {}})
    changed = sample.model_copy(
        update={
            "trajectory": sample.trajectory.model_copy(
                update={
                    "frames": frames[:2] + (latest,) + frames[3:],
                    "events": sample.trajectory.events[:1],
                },
            )
        }
    )
    altered = temporal_graph(changed, 2)
    assert original.order == altered.order and original.events == altered.events
    for x, y in zip(original.frames, altered.frames, strict=True):
        assert torch.equal(x.data.x, y.data.x)
        assert torch.equal(x.data.edge_index, y.data.edge_index)
    assert (
        original.frames[0].data.edge_index.size(1)
        - original.frames[1].data.edge_index.size(1)
        == 2
    )
    assert not torch.equal(
        labels_for(sample, "cascade")["events"].values,
        labels_for(changed, "cascade")["events"].values,
    )
    state = SwitchState(present=False, in_service=False)
    eid = sample.case.branches[0].id
    absent = frames[1].model_copy(update={"states": {**frames[1].states, eid: state}})
    graph = static_graph(sample, frame=absent)
    assert not graph.data.branch_present[0] and graph.order.edge_ids[0] == eid


@pytest.mark.parametrize("model_name", ["mlp", "graphsage", "transformer", "temporal"])
def test_model_forward_and_backward(model_name):
    torch.set_num_threads(1)
    samples = [synthetic(i, Random(i)) for i in (0, 1)]
    if model_name == "temporal":
        model = build_model(
            model_name, node_dim=NODE_DIM, edge_dim=EDGE_DIM, hidden=16, horizon=3
        )
        inputs = batch_histories([temporal_graph(sample, 2) for sample in samples])
        assert model(inputs)["events"].shape == (9, 3)
    else:
        model = build_model(
            model_name,
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            global_dim=GLOBAL_DIM,
            hidden=16,
            fields={"vertex": ("node", 2), "line": ("edge", 1), "grid": ("graph", 3)},
        )
        inputs = batch_graphs([static_graph(sample) for sample in samples])
        result = model(inputs)
        assert [tuple(x.shape) for x in result.values()] == [(9, 2), (9, 1), (2, 3)]
    sum(x.square().mean() for x in model(inputs).values()).backward()
    assert any(
        p.grad is not None and p.grad.isfinite().all().item()
        for p in model.parameters()
    )

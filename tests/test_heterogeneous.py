from random import Random

import torch

from gridml.contracts import EntityOrder
from gridml.data import DatasetStore
from gridml.domain import (
    Generator,
    Load,
    Measurement,
    MeasurementSet,
    Power,
    Shunt,
    SwitchState,
)
from gridml.experiment_data import ExperimentConfig
from gridml.experiments import run
from gridml.fixtures import synthetic, two_bus
from gridml.inference import infer
from gridml.models import build_model
from gridml.representations import (
    EDGE_DIM,
    GLOBAL_DIM,
    NODE_DIM,
    Graph,
    batch_graphs,
    heterogeneous_graph,
)


def _typed(sample):
    case = sample.case
    gt = Generator(id="typed-generator", bus=case.buses[0].id, pmax_mw=60.0)
    load = Load(id="typed-load", bus=case.buses[0].id, p_mw=10.0, q_mvar=4.0)
    shunt = Shunt(id="typed-shunt", bus=case.buses[-1].id, b_pu=0.01)
    edges = list(case.branches)
    edges[0] = edges[0].model_copy(update={"kind": "transformer", "tap": 1.05})
    case = case.model_copy(
        update={
            "branches": tuple(edges),
            "generators": (*case.generators, gt),
            "loads": (load,),
            "shunts": (shunt,),
        }
    )
    condition = sample.condition.model_copy(
        update={
            "load": {load.id: Power(p_mw=32.0, q_mvar=8.0)},
            "dispatch": {gt.id: Power(p_mw=20.0)},
        }
    )
    return sample.model_copy(update={"case": case, "condition": condition})


def _as_example(sample, **kwargs):
    graph, ids = heterogeneous_graph(sample, **kwargs)
    return Graph(graph, EntityOrder(sample.id, ids["bus"], ids["physical_branch"]))


def test_dynamic_features_measurements_and_online_relations():
    sample = _typed(synthetic(1, Random(0)))
    at = sample.condition.time_s
    transformer = sample.case.branches[0].id
    sample = sample.model_copy(
        update={
            "measurements": MeasurementSet(
                records=(
                    Measurement(
                        device_id=transformer,
                        variable="amp",
                        unit="pu",
                        time_s=at,
                        source="sensor",
                        value=0.8,
                    ),
                    Measurement(
                        device_id=transformer,
                        variable="amp",
                        unit="pu",
                        time_s=at + 2,
                        source="sensor",
                        value=10.0,
                    ),
                )
            )
        }
    )
    graph = _as_example(sample, observation=("amp", "pu"), cutoff=at).data
    torch.testing.assert_close(graph["generator"].x[0, 5:7], torch.tensor([0.2, 0.0]))
    torch.testing.assert_close(graph["load"].x[0, :2], torch.tensor([0.32, 0.08]))
    torch.testing.assert_close(graph["transformer"].x[0, -2:], torch.tensor([0.8, 1.0]))
    assert graph["transformer", "from_terminal", "bus"].edge_index.numel() == 2
    changed = sample.model_copy(
        update={
            "condition": sample.condition.model_copy(
                update={"states": {transformer: SwitchState(in_service=False)}}
            )
        }
    )
    graph = _as_example(changed).data
    assert graph["transformer", "from_terminal", "bus"].edge_index.numel() == 0
    assert graph["transformer"].present.item() is True


def test_mixed_type_count_order_gradient_and_training(tmp_path):
    torch.manual_seed(7)
    sample = _typed(synthetic(1, Random(3)))
    a, b = _as_example(sample), _as_example(synthetic(2, Random(4)))
    model = build_model(
        "hetero",
        node_dim=NODE_DIM,
        edge_dim=EDGE_DIM,
        global_dim=GLOBAL_DIM,
        hidden=12,
        fields={"bus_v": ("node", 2), "line_y": ("edge", 1)},
    )
    alone_a = model(batch_graphs([a]))
    alone_b = model(batch_graphs([b]))
    together = model(batch_graphs([a, b]))
    for field, values in together.items():
        torch.testing.assert_close(
            values, torch.cat((alone_a[field], alone_b[field])), atol=1e-6, rtol=1e-6
        )
    sum(value.square().mean() for value in together.values()).backward()
    assert model.encoders["transformer"].weight.grad.abs().sum() > 0
    cfg = ExperimentConfig(task="power_flow", model="hetero", epochs=1, batch_size=3)
    cases = [_typed(two_bus(i, Random(i))) for i in range(9)]
    store = DatasetStore(tmp_path)
    version = store.save(cases)
    path, report = run(tmp_path, version, cfg)
    assert report["test_metrics"]["voltage"]["n"] > 0
    assert report["test_metrics"]["flow"]["n"] > 0
    unlabeled = store.save([c.model_copy(update={"snapshot": None}) for c in cases[:2]])
    assert len(list(infer(tmp_path, unlabeled, path / "best.pt"))) == 18

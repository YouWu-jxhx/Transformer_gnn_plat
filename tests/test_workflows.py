import json
from random import Random

import pytest
import torch
from torch import nn

from gridml.cli import demo
from gridml.contracts import Batch, EntityOrder, FieldSpec, Target
from gridml.data import DatasetStore
from gridml.experiment_data import ExperimentConfig, prepare
from gridml.experiments import compare_runs, run
from gridml.fixtures import two_bus
from gridml.metrics import binary, ranking
from gridml.tasks import SupervisedTask
from gridml.training import TrainingEngine, seed_everything


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_all_workflows(tmp_path):
    summary = read(demo(tmp_path, 24, 2, "cpu"))
    assert {row["task"] for row in summary} == {
        "power_flow",
        "fault_prediction",
        "fault_identification",
        "susceptibility",
        "criticality",
        "cascade",
    }
    for row in summary:
        directory = tmp_path / "experiments" / row["run"].split("\\")[-1].split("/")[-1]
        report = read(directory / "experiment.json")
        assert report["completed_epoch"] == 2 and report["global_step"] >= 2
        assert (directory / "last.pt").is_file() and (directory / "best.pt").is_file()
        sample_map = {x.id: x for x in DatasetStore(tmp_path).load(row["dataset"])}
        results = read(directory / "predictions.json")
        assert results and {p["sample_id"] for p in results} == set(
            report["split"]["test"]
        )
        for value in results:
            sample = sample_map[value["sample_id"]]
            ids = (
                sample.case.buses
                if value["entity_level"] == "node"
                else sample.case.branches
            )
            assert value["entity_id"] in {device.id for device in ids}
        if row["task"] == "power_flow":
            physics = read(directory / "physics.json")
            assert all(
                c["passed"] is True
                for row in physics
                for c in row["reference"]
                if c["applicable"]
            )
            assert any(
                c["passed"] is False for row in physics for c in row["prediction"]
            )
        if row["task"] == "fault_prediction":
            probes = read(directory / "probes.json")
            assert probes["activation_count"] > 0 and probes["linear_cka"] > 0
            assert [p["hidden"] for p in probes["probes"]] == [None, 8, None, 8]
            assert all(
                not set(p["train_ids"]) & set(p["test_ids"]) for p in probes["probes"]
            )
        if row["task"] == "cascade":
            assert all(
                p["time_s"] >= sample_map[p["sample_id"]].trajectory.frames[2].time_s
                for p in results
            )


def test_resume_exact_and_same_split_for_comparison(tmp_path):
    version = DatasetStore(tmp_path).save([two_bus(i, Random(i)) for i in range(12)])
    cfg = ExperimentConfig(
        task="power_flow", model="graphsage", epochs=3, seed=12, batch_size=4
    )
    uninterrupted, _ = run(tmp_path, version, cfg, run_id="continuous")
    run(tmp_path, version, cfg.model_copy(update={"epochs": 1}), run_id="resumed")
    resumed, record = run(tmp_path, version, cfg, run_id="resumed", resume=True)
    assert record["started_from_epoch"] == 1 and record["completed_epoch"] == 3
    assert read(uninterrupted / "training.json") == read(resumed / "training.json")
    one = torch.load(uninterrupted / "last.pt", weights_only=True)
    two = torch.load(resumed / "last.pt", weights_only=True)
    assert one["step"] == two["step"] and one["scheduler"] == two["scheduler"]
    assert all(torch.equal(p, two["model"][k]) for k, p in one["model"].items())
    group = compare_runs(
        tmp_path,
        version,
        cfg.model_copy(update={"epochs": 1}),
        ["mlp", "graphsage"],
        [8, 12],
    )
    report = read(group / "comparison.json")
    splits = [
        read(tmp_path / "experiments" / x["run_id"] / "experiment.json")["split"]
        for x in report["runs"]
    ]
    assert len(report["runs"]) == 4 and all(split == splits[0] for split in splits)
    assert report["validation_loss"]["mlp"]["seed_mean_interval_95_t"] is not None
    assert report["selection_partition"] == "validation"
    chosen = report["test_evaluation"]["run_id"]
    assert chosen == report["selected"]["run_id"]
    for row in report["runs"]:
        experiment = read(tmp_path / "experiments" / row["run_id"] / "experiment.json")
        assert ("test_metrics" in experiment) == (row["run_id"] == chosen)


def test_unseen_values_do_not_refit_preprocessing():
    samples = [two_bus(i, Random(i)) for i in range(10)]
    cfg = ExperimentConfig(task="power_flow", model="mlp")
    split, fit, *_ = prepare(samples, cfg)
    ix = next(i for i, s in enumerate(samples) if s.id == split.test[0])
    sample = samples[ix]
    raw = sample.condition.buses
    raw = {**raw, "load:40": raw["load:40"].model_copy(update={"p_mw": -100000.0})}
    samples[ix] = sample.model_copy(
        update={"condition": sample.condition.model_copy(update={"buses": raw})}
    )
    _, after, *_ = prepare(samples, cfg)
    assert fit.parameters() == after.parameters()


def test_custom_representation_task_and_model(tmp_path):
    seed_everything(7)
    model = nn.Sequential(nn.Linear(1, 4), nn.Tanh(), nn.Linear(4, 1))

    class GraphLevelTask(SupervisedTask):
        def loss(self, outputs, targets):
            target = targets["custom"]
            return (
                outputs["custom"][target.mask] - target.values[target.mask]
            ).abs().mean() ** 2

    class DenseModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = model

        def forward(self, values):
            return {"custom": self.body(values["tabular"])}

    inputs = torch.arange(3).float()[:, None]
    target = Target(inputs * 2.0, torch.ones_like(inputs, dtype=torch.bool))
    task = GraphLevelTask(
        {"custom": FieldSpec("graph", ("total",))}, {"custom": "regression"}
    )

    def batches(_):
        return [
            Batch(
                {"tabular": inputs},
                {"custom": target},
                tuple(EntityOrder(str(i), (), ()) for i in range(3)),
            )
        ]

    wrapped = DenseModel()
    engine = TrainingEngine(
        wrapped, task, torch.optim.SGD(wrapped.parameters(), lr=0.05)
    )
    history = engine.fit(
        batches, batches, epochs=3, directory=tmp_path, context={"extension": True}
    )
    _, metrics = engine.evaluate(batches(0))
    assert len(history) == 3 and "rmse" in metrics["custom"]
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_tied_metric_and_empty_positive():
    report = binary([0, 1, 0, 1], [0.5] * 4)
    assert report["roc_auc"] == 0.5 and report["average_precision"] == 0.5
    assert binary([0, 0], [0.5, 0.1])["average_precision"] is None
    assert ranking([2, 1, 0], [1, 1, 1])["ndcg_at_5"] == pytest.approx(
        ranking([0, 1, 2], [1, 1, 1])["ndcg_at_5"]
    )

from random import Random

import pytest
import torch
from torch import nn

from gridml.data import DatasetStore
from gridml.experiment_data import ExperimentConfig
from gridml.experiments import run
from gridml.fixtures import synthetic, two_bus
from gridml.inference import infer
from gridml.interpretability import intervene
from gridml.tasks import labels_for


def test_best_checkpoint_recovers_and_predicts_unlabeled(tmp_path):
    store = DatasetStore(tmp_path)
    samples = [two_bus(i, Random(i)) for i in range(12)]
    config = ExperimentConfig(task="power_flow", model="mlp", epochs=1, batch_size=4)
    dataset = store.save(samples)
    path, _ = run(tmp_path, dataset, config, run_id="interrupted")
    best = path / "best.pt"
    best.unlink()
    path, report = run(tmp_path, dataset, config, run_id="interrupted", resume=True)
    assert (
        best.is_file()
        and report["started_from_epoch"] == report["completed_epoch"] == 1
    )
    unlabeled = store.save(
        [s.model_copy(update={"snapshot": None}) for s in samples[:2]]
    )
    rows = list(infer(tmp_path, unlabeled, best))
    assert len(rows) == 18 and all(row["eligible"] for row in rows)
    assert {row["sample_id"] for row in rows} == {s.id for s in samples[:2]}
    with pytest.raises(ValueError, match="best.pt"):
        list(infer(tmp_path, unlabeled, path / "last.pt"))


def test_fault_labels_require_observed_followup():
    sample = synthetic(1, Random(8)).model_copy(update={"labels": {}})
    labels = labels_for(sample, "fault_prediction", fault_window_seconds=2.0)[
        "fault_prediction"
    ]
    assert labels.values.sum().item() == 2 and labels.mask.all()
    with pytest.raises(ValueError, match="complete outcome observation"):
        labels_for(sample, "fault_prediction", fault_window_seconds=6.0)


def test_intervention_scope():
    model = nn.Sequential(nn.Identity())
    original = torch.ones(4)
    with intervene(model, "0", torch.zeros_like):
        assert not model(original).any()
    assert torch.equal(model(original), original)

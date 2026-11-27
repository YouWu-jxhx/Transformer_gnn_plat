from random import Random

import pytest
import torch

from gridml.data import DatasetStore
from gridml.experiment_data import ExperimentConfig
from gridml.experiments import run
from gridml.fixtures import two_bus


def test_checkpoint_migration_validates_old_config_and_split(tmp_path):
    samples = [two_bus(i, Random(i)) for i in range(9)]
    version = DatasetStore(tmp_path).save(samples)
    config = ExperimentConfig(task="power_flow", model="graphsage", epochs=1)
    folder, _ = run(tmp_path, version, config, run_id="prior")
    path = folder / "last.pt"
    state = torch.load(path, weights_only=True)
    state["context"]["source_sha256"] = "prior-source"
    for new_key in (
        "temporal_axis",
        "quality_policy",
        "require_recorded_states",
        "physics",
        "probes",
    ):
        del state["context"]["config"][new_key]
    torch.save(state, path)
    config = config.model_copy(update={"epochs": 2})
    with pytest.raises(ValueError, match="configuration differs"):
        run(tmp_path, version, config, run_id="prior", resume=True)
    with pytest.raises(ValueError, match="identical config"):
        run(
            tmp_path,
            version,
            config.model_copy(update={"seed": 44}),
            run_id="prior",
            resume=True,
            allow_source_change=True,
        )
    _, report = run(
        tmp_path, version, config, run_id="prior", resume=True, allow_source_change=True
    )
    assert report["resumed_from_source_sha256"] == "prior-source"
    assert report["started_from_epoch"] == 1 and report["completed_epoch"] == 2

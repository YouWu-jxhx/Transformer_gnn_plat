import os
import shutil
from pathlib import Path
from random import Random

import pytest

from gridml.accfm import AcCfmAdapter
from gridml.data import DatasetStore, quality
from gridml.experiment_data import ExperimentConfig, prepare
from gridml.fixtures import synthetic
from gridml.representations import temporal_graph
from gridml.splits import SplitEntry, describe_split, make_split


@pytest.fixture
def upstream_path():
    configured = os.environ.get("GRIDML_ACCFM_ROOT")
    if not configured:
        pytest.skip("GRIDML_ACCFM_ROOT must point to the local AC-CFM checkout")
    return Path(configured)


def test_actual_legacy_and_signed_ac_cfm_import(tmp_path, upstream_path):
    adapter = AcCfmAdapter(60)
    legacy = upstream_path / "evidence/verified-row9"
    signed = (
        upstream_path
        / "runs/final-quality-20261126-validation/cases/custom/scenario_000001"
    )
    (first,) = adapter.load(legacy)
    assert (len(first.case.buses), len(first.case.branches)) == (118, 186)
    assert first.simulation.schema_version == 1 and first.simulation.seed == 118003
    assert first.initial_fault.device_ids == ("branch:9",)
    assert first.trajectory.results["ls_total"] == pytest.approx(0.55452593252622384)
    assert len(first.trajectory.frames) == 301
    assert first.trajectory.frames[1].states["branch:9"].in_service is False
    assert first.trajectory.terminal.converged is None
    assert any(f.converged is False for f in first.trajectory.frames)
    assert all(event.time_s <= 1 for event in temporal_graph(first, 2).events)
    assert any(
        frame.stage == "ac_pf_input" and frame.buses
        for frame in first.trajectory.frames
    )
    assert all(frame.observed_devices is not None for frame in first.trajectory.frames)
    store = DatasetStore(tmp_path)
    version = store.ingest([legacy, signed], adapter)
    manifest = store.manifest(version)
    assert {Path(row["path"]).name for row in manifest["raw"]} >= {
        "metadata.json",
        "events.jsonl",
        "numeric.mat",
        "record.mat",
        "checksums.json",
        "plan.json",
        "plan.mat",
    }
    samples = store.load(version)
    second = next(s for s in samples if s.simulation.schema_version == 2)
    assert second.simulation.configuration["config"]["operating_point"] == "opf"
    assert second.trajectory.time_axis == "journal_step" and second.snapshot is None
    assert quality(samples)["topology_count"] == 2


def test_actual_ac_cfm_checksum_detects_tamper(tmp_path, upstream_path):
    path = (
        upstream_path
        / "runs/final-quality-20261126-validation/cases/custom/scenario_000001"
    )
    copied = tmp_path / "check"
    shutil.copytree(path, copied)
    (sample,) = AcCfmAdapter(60).load(copied)
    assert "unavailable_frozen_plan" in sample.simulation.quality_flags
    with (copied / "events.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        AcCfmAdapter(60).load(copied)


def test_quality_keeps_and_flags_bad_windows_and_duplicate_episodes():
    first, second = (synthetic(i, Random(i)) for i in (1, 2))
    short, duplicate = (
        first.model_copy(update={"id": "short"}),
        first.model_copy(update={"id": "duplicate"}),
    )
    summary = quality([first, second, short, duplicate], history=3, horizon=3)
    assert summary["topology_count"] == 2
    assert summary["issue_counts"]["repeated_episode"] == 3
    assert summary["issue_counts"]["insufficient_followup"] == 4
    assert summary["sample_count"] == 4 and summary["event_count"] == 12


def test_group_diagnostics_distinguish_topology_and_episode():
    samples = [
        synthetic(0, Random(i)).model_copy(
            update={
                "id": str(i),
                "groups": {"initial_fault": str(i)},
                "trajectory": synthetic(0, Random(i)).trajectory.model_copy(
                    update={"id": str(i)}
                ),
                "origin": synthetic(0, Random(i)).origin.model_copy(
                    update={"raw_id": str(i)}
                ),
            }
        )
        for i in range(6)
    ]
    diagnostics = {}
    config = ExperimentConfig(
        task="cascade", model="event_temporal", strategy="initial_fault"
    )
    prepare(samples, config, diagnostics=diagnostics)
    factors = diagnostics["factor_independence"]
    assert factors["initial_fault"]["isolated"] and factors["episode"]["isolated"]
    assert not factors["topology"]["isolated"]
    assert diagnostics["window_overlap"]["train:test"]["input_or_target"]
    with pytest.raises(ValueError, match="at least three"):
        prepare(samples, config.model_copy(update={"strategy": "topology"}))
    timelines = [
        SplitEntry(id=str(i), input_start=i, input_end=i + 0.3, target_end=i + 1)
        for i in range(12)
    ]
    split = make_split(timelines, "temporal", cutoffs=(4, 8))
    result = describe_split(timelines, split)
    assert result["purged_samples"] == ["3", "7"]
    assert not any(
        pair["input_or_target"] for pair in result["window_overlap"].values()
    )

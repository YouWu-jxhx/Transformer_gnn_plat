import csv
import json
import math
from random import Random

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from scipy.io import savemat

from gridml.adapters import CanonicalAdapter, MatpowerAdapter
from gridml.data import DatasetStore
from gridml.domain import Branch, GridCase, Measurement, Sample
from gridml.fixtures import two_bus
from gridml.splits import SplitEntry, audit_split, make_split


def test_devices_and_measurements():
    sample = two_bus(0, Random(1))
    case = sample.case
    with pytest.raises(ValidationError, match="duplicate"):
        GridCase.model_validate({**case.model_dump(), "branches": case.branches * 2})
    with pytest.raises(ValidationError, match="unknown terminal"):
        GridCase.model_validate(
            {
                **case.model_dump(),
                "branches": (
                    Branch(
                        id="bad",
                        from_bus="missing",
                        to_bus=case.buses[0].id,
                        r_pu=0,
                        x_pu=0.1,
                    ),
                ),
            }
        )
    assert (
        Measurement(
            device_id="b", variable="P", unit="MW", time_s=0, source="meter", value=0
        ).value
        == 0
    )
    with pytest.raises(ValidationError):
        Measurement(device_id="b", variable="P", unit="MW", time_s=0, source="meter")


def test_formats_versions_and_new_adapter(tmp_path):
    sample = two_bus(0, Random(3))
    record = sample.model_dump_json()
    json_path = tmp_path / "grid.json"
    json_path.write_text(record, encoding="utf-8")
    csv_path = tmp_path / "grid.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_json"])
        writer.writeheader()
        writer.writerow({"sample_json": record})
    npz_path, h5_path, parquet_path = [
        tmp_path / f"grid.{ext}" for ext in ("npz", "h5", "parquet")
    ]
    np.savez(npz_path, sample_json=[record])
    with h5py.File(h5_path, "w") as hdf:
        hdf.create_dataset("sample_json", data=[record], dtype=h5py.string_dtype())
    pq.write_table(pa.table({"sample_json": [record]}), parquet_path)
    for path in (json_path, csv_path, npz_path, h5_path, parquet_path):
        assert CanonicalAdapter().load(path) == (sample,)
    source = tmp_path / "independent.xyz"
    source.write_text(f"metadata|{record}", encoding="utf-8")

    class PipeAdapter:
        def load(self, path):
            _, _, raw = path.read_text(encoding="utf-8").partition("|")
            return (Sample.model_validate_json(raw),)

    store = DatasetStore(tmp_path)
    version = store.ingest([source], PipeAdapter(), {"source_format": "pipe"})
    assert store.load(version) == (sample,)
    assert store.ingest([source], PipeAdapter(), {"source_format": "pipe"}) == version
    manifest = store.manifest(version)
    assert len(manifest["raw"][0]["sha256"]) == 64
    assert manifest["raw"][0]["sample_ids"] == [sample.id]
    manifest["quality"]["sample_count"] = -1
    (store.root / f"{version}.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        store.load(version)


def test_matpower_data_only_and_separate_result(tmp_path):
    source = tmp_path / "tiny.m"
    source.write_text(
        """
    function mpc = tiny
    mpc.version = '2';
    mpc.baseMVA = 100;
    mpc.bus = [
        10 3 0 0 0 0 1 1 5 110 1 1.1 0.9;
        40 1 20 4 0 0 1 1 0 110 1 1.1 0.9;
    ];
    mpc.gen = [10 25 4 40 -40 1 100 1 100 0];
    mpc.branch = [
        10 40 0.01 0.1 0 100 0 0 1.05 10 1 -360 360;
        10 40 0.02 0.2 0 0 0 0 0 0 0 -360 360;
    ];
    """,
        encoding="utf-8",
    )
    adapter = MatpowerAdapter(50)
    (sample,) = adapter.load(source)
    assert sample.case.frequency_hz == 50 and sample.snapshot is None
    assert sample.case.branches[0].shift_rad == pytest.approx(math.pi / 18)
    assert (
        sample.case.branches[1].rate_mva is None
        and not sample.case.branches[1].in_service
    )
    assert sample.case.branches[1].id != sample.case.branches[0].id
    assert sample.condition.buses["bus:10"].p_mw is None
    assert sample.condition.buses["bus:40"].p_mw == -20
    raw = adapter.parse_literal(source.read_text(encoding="utf-8"))
    export = tmp_path / "tiny.mat"
    savemat(export, {"mpc": raw})
    assert adapter.load(export)[0].case.branches[0].tap == 1.05
    solved = {
        **raw,
        "success": 1,
        "branch": [row + [0, 0, 0, 0] for row in raw["branch"]],
    }
    paired = adapter.from_mapping(
        "tiny", raw, "tiny-input", result=solved, result_source="tiny-solved"
    )
    assert (
        paired.snapshot.converged is True and paired.snapshot.buses["bus:10"].p_mw == 25
    )
    assert paired.condition.buses["bus:10"].p_mw is None
    with pytest.raises(ValueError, match="separate"):
        MatpowerAdapter(50, solved=True).load(source)


@pytest.mark.parametrize(
    "key",
    [
        "group",
        "episode",
        "initial_fault",
        "operating_condition",
        "topology",
        "network_case",
    ],
)
def test_split_groups(key):
    entries = [SplitEntry(id=f"s{i}", groups={key: str(i // 2)}) for i in range(12)]
    split = make_split(entries, key, 42, group_key=key)
    assert make_split(list(reversed(entries)), key, 42, group_key=key) == split
    audit_split(entries, split, (key,))


def test_temporal_purging_and_leakage():
    entries = [
        SplitEntry(id=str(i), input_start=i, target_end=i + 1) for i in range(12)
    ]
    split = make_split(entries, "temporal", cutoffs=(4, 8))
    assert split.dropped == ("3", "7")
    audit_split(entries, split)
    entries = [
        entry.model_copy(update={"groups": {"episode": "same"}}) for entry in entries
    ]
    with pytest.raises(ValueError, match="crosses partitions"):
        make_split(entries, "random", seed=1)

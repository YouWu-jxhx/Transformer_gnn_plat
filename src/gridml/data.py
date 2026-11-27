"""Versioned canonical datasets and raw source provenance."""

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .adapters import DataAdapter
from .domain import Sample

SCHEMA_VERSION = 1


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(canonical_bytes(value) + b"\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _digest(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def quality(samples: Sequence[Sample]) -> dict:
    return {
        "sample_count": len(samples),
        "case_count": len({s.case.id for s in samples}),
        "episode_count": len({s.trajectory.id for s in samples if s.trajectory}),
        "nonconverged": sum(
            s.snapshot is not None and s.snapshot.converged is False for s in samples
        ),
        "missing_snapshots": sum(s.snapshot is None for s in samples),
        "missing_operating_fields": sum(
            v is None
            for s in samples
            for row in s.condition.buses.values()
            for v in row.model_dump().values()
        ),
        "unobserved_or_invalid": sum(
            m.quality != "valid" for s in samples for m in s.measurements.records
        ),
        "branches": sorted({len(s.case.branches) for s in samples}),
        "buses": sorted({len(s.case.buses) for s in samples}),
        "data_sources": sorted({s.origin.source for s in samples}),
    }


class DatasetStore:
    def __init__(self, workspace: Path):
        self.root = workspace / "datasets" / "processed"

    def ingest(
        self,
        sources: Iterable[Path],
        adapter: DataAdapter,
        config: dict | None = None,
    ) -> str:
        samples = []
        raw = []
        for source in sources:
            before = hashlib.sha256(source.read_bytes()).hexdigest()
            imported = adapter.load(source)
            after = hashlib.sha256(source.read_bytes()).hexdigest()
            if before != after:
                raise ValueError(f"source changed during ingestion: {source}")
            samples.extend(imported)
            raw.append(
                {
                    "path": str(source.resolve()),
                    "sha256": before,
                    "sample_ids": [sample.id for sample in imported],
                }
            )
        return self.save(samples, raw=raw, config=config)

    def save(
        self,
        samples: Iterable[Sample],
        *,
        raw: Sequence[Mapping] = (),
        config: dict | None = None,
    ) -> str:
        records = sorted(samples, key=lambda sample: sample.id)
        if not records or len({s.id for s in records}) != len(records):
            raise ValueError("dataset must contain unique sample IDs")
        payload = {
            "schema_version": SCHEMA_VERSION,
            "raw": sorted(raw, key=canonical_bytes),
            "config": config or {},
            "samples": [entry.model_dump(mode="json") for entry in records],
            "quality": quality(records),
        }
        version = _digest(payload)
        path = self.root / f"{version}.json"
        if path.exists():
            self.manifest(version)
        else:
            write_json(path, payload)
        return version

    def manifest(self, version: str) -> dict:
        if len(version) != 64 or any(c not in "0123456789abcdef" for c in version):
            raise ValueError("invalid dataset fingerprint")
        payload = json.loads(
            (self.root / f"{version}.json").read_text(encoding="utf-8")
        )
        if _digest(payload) != version or payload["schema_version"] != SCHEMA_VERSION:
            raise ValueError("dataset fingerprint or schema mismatch")
        return payload

    def load(self, version: str) -> tuple[Sample, ...]:
        return tuple(
            Sample.model_validate(row) for row in self.manifest(version)["samples"]
        )

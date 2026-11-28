"""External source adapters. MATLAB source is parsed as numeric data only."""

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.io import loadmat

from .domain import (
    Branch,
    BranchFlow,
    Bus,
    BusInput,
    BusState,
    Generator,
    GridCase,
    GridSnapshot,
    Load,
    OperatingCondition,
    Origin,
    Power,
    Sample,
    Shunt,
)


class DataAdapter(Protocol):
    def load(self, path: Path) -> tuple[Sample, ...]: ...


@dataclass(frozen=True)
class CanonicalAdapter:
    """Load JSON records or a sample_json column in CSV/NPZ/HDF5/Parquet."""

    def load(self, path: Path) -> tuple[Sample, ...]:
        suffix = path.suffix.lower()
        if suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            rows = raw if isinstance(raw, list) else [raw]
            return tuple(Sample.model_validate(row) for row in rows)
        if suffix == ".csv":
            with path.open(newline="", encoding="utf-8-sig") as stream:
                rows = [row["sample_json"] for row in csv.DictReader(stream)]
        elif suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                rows = data["sample_json"].tolist()
        elif suffix in {".h5", ".hdf5"}:
            import h5py

            with h5py.File(path) as data:
                rows = data["sample_json"].asstr()[:].tolist()
        elif suffix == ".parquet":
            import pyarrow.parquet as pq

            rows = pq.read_table(path, columns=["sample_json"])[
                "sample_json"
            ].to_pylist()
        else:
            raise ValueError(f"unsupported canonical format: {suffix}")
        return tuple(Sample.model_validate_json(row) for row in rows)


@dataclass(frozen=True)
class MatpowerAdapter:
    """Read literal MATPOWER v2 .m cases or .mat mpc exports."""

    frequency_hz: float
    solved: bool = False

    def load(self, path: Path) -> tuple[Sample, ...]:
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        suffix = path.suffix.lower()
        if suffix == ".m":
            case = self.parse_literal(raw.decode("utf-8-sig"))
        elif suffix == ".mat":
            if self.solved:
                raise ValueError(
                    "use from_mapping with original inputs and the separate .mat result"
                )
            case = loadmat(path, simplify_cells=True)["mpc"]
        else:
            raise ValueError("MATPOWER input must be a .m or .mat file")
        return (self.from_mapping(path.stem, case, str(path), checksum),)

    @staticmethod
    def parse_literal(text: str) -> dict:
        clean = re.sub(r"%[^\n]*", "", text)
        version = re.search(r"\bmpc\.version\s*=\s*['\"]([^'\"]+)['\"]", clean)
        base = re.search(r"\bmpc\.baseMVA\s*=\s*([^;]+);", clean)
        if version is None or version[1] != "2" or base is None:
            raise ValueError("expected a literal MATPOWER version 2 case")
        result = {"version": "2", "baseMVA": float(base[1])}
        for name in ("bus", "branch", "gen"):
            matrix = re.search(rf"\bmpc\.{name}\s*=\s*\[([^\]]*)\]\s*;", clean)
            if matrix is None:
                raise ValueError(f"missing literal mpc.{name} matrix")
            result[name] = [
                [float(cell) for cell in row.replace(",", " ").split()]
                for row in re.split(r";|\n", matrix[1].replace("...\n", " "))
                if row.strip()
            ]
        return result

    def from_mapping(
        self,
        case_id: str,
        raw: dict,
        source: str,
        checksum: str | None = None,
        *,
        result: dict | None = None,
        result_source: str | None = None,
    ) -> Sample:
        if str(raw.get("version")) != "2":
            raise ValueError("expected MATPOWER v2")
        bus_rows = _rows(raw["bus"], 13, "bus")
        branch_rows = _rows(raw["branch"], 13, "branch")
        generator_rows = _rows(raw["gen"], 10, "gen")
        base = float(raw["baseMVA"])

        def origin(key):
            return Origin(source=source, raw_id=key, checksum=checksum)

        kinds = {1: "PQ", 2: "PV", 3: "Slack", 4: "Isolated"}
        bus_ids = [_bus_id(row[0]) for row in bus_rows]
        buses = tuple(
            Bus(
                id=bid,
                origin=origin(bid),
                kind=kinds[_integer(row[1])],
                in_service=row[1] != 4,
                base_kv=row[9],
                vmax_pu=row[11],
                vmin_pu=row[12],
                reference_rad=math.radians(row[8]) if row[1] == 3 else 0,
            )
            for bid, row in zip(bus_ids, bus_rows, strict=True)
        )
        branches = tuple(
            Branch(
                id=f"branch:{i}",
                origin=origin(f"branch-row:{i}"),
                from_bus=_bus_id(row[0]),
                to_bus=_bus_id(row[1]),
                r_pu=row[2],
                x_pu=row[3],
                b_pu=row[4],
                rate_mva=row[5] or None,
                tap=row[8] or 1,
                shift_rad=math.radians(row[9]),
                in_service=row[10] > 0,
                kind="transformer" if row[8] or row[9] else "line",
            )
            for i, row in enumerate(branch_rows, 1)
        )
        generators = tuple(
            Generator(
                id=f"gen:{i}",
                origin=origin(f"gen-row:{i}"),
                bus=_bus_id(row[0]),
                in_service=row[7] > 0,
                pmin_mw=row[9],
                vm_set_pu=float(row[5]) if row[5] > 0 else None,
                pmax_mw=row[8],
                qmin_mvar=row[4],
                qmax_mvar=row[3],
            )
            for i, row in enumerate(generator_rows, 1)
        )
        loads = tuple(
            Load(
                id=f"load:{bid}",
                origin=origin(f"{bid}:Pd,Qd"),
                bus=bid,
                p_mw=row[2],
                q_mvar=row[3],
                in_service=bus.in_service,
            )
            for bid, row, bus in zip(bus_ids, bus_rows, buses, strict=True)
        )
        shunts = tuple(
            Shunt(
                id=f"shunt:{bid}",
                origin=origin(f"{bid}:Gs,Bs"),
                bus=bid,
                g_pu=row[4] / base,
                b_pu=row[5] / base,
                in_service=bus.in_service,
            )
            for bid, row, bus in zip(bus_ids, bus_rows, buses, strict=True)
            if row[4] or row[5]
        )
        case = GridCase(
            id=case_id,
            base_mva=base,
            frequency_hz=self.frequency_hz,
            buses=buses,
            branches=branches,
            generators=generators,
            loads=loads,
            shunts=shunts,
        )
        active = {}
        for gen, row in zip(generators, generator_rows, strict=True):
            if gen.in_service:
                active.setdefault(gen.bus, []).append(row)
        for bus in buses:
            if bus.kind in {"PV", "Slack"}:
                voltage_setpoints = {row[5] for row in active.get(bus.id, [])}
                if len(voltage_setpoints) != 1:
                    raise ValueError(
                        f"missing or conflicting generator setpoints on {bus.id}"
                    )
        external_buses = {}
        for bus, load in zip(buses, loads, strict=True):
            online = active.get(bus.id, [])
            external_buses[bus.id] = BusInput(
                p_mw=sum(g[1] for g in online) - load.p_mw
                if bus.kind != "Slack"
                else None,
                q_mvar=sum(g[2] for g in online) - load.q_mvar
                if bus.kind == "PQ"
                else None,
                vm_set_pu=online[0][5]
                if online and bus.kind in {"Slack", "PV"}
                else None,
                va_set_rad=bus.reference_rad if bus.kind == "Slack" else None,
            )
        condition = OperatingCondition(
            id=case_id,
            time_s=0,
            buses=external_buses,
            load={load.id: Power(p_mw=load.p_mw, q_mvar=load.q_mvar) for load in loads},
            dispatch={
                gen.id: Power(
                    p_mw=row[1] if external_buses[gen.bus].p_mw is not None else None,
                    q_mvar=row[2]
                    if external_buses[gen.bus].q_mvar is not None
                    else None,
                )
                for gen, row in zip(generators, generator_rows, strict=True)
                if gen.in_service
            },
        )
        if self.solved and result is None:
            raise ValueError(
                "solved MATPOWER data requires separate pre-solve and result mappings"
            )
        snapshot = None
        if result is not None:
            if not result_source or float(result["baseMVA"]) != base:
                raise ValueError("result requires explicit source and matching baseMVA")
            solved_bus = _rows(result["bus"], 13, "solved bus")
            solved_branch = _rows(result["branch"], 17, "solved branch")
            solved_gen = _rows(result["gen"], 10, "solved gen")
            if (
                [_bus_id(row[0]) for row in solved_bus] != bus_ids
                or not np.array_equal(solved_branch[:, :13], branch_rows[:, :13])
                or len(solved_gen) != len(generator_rows)
                or not np.array_equal(
                    solved_gen[:, [0, 3, 4, 5, 6, 7, 8, 9]],
                    generator_rows[:, [0, 3, 4, 5, 6, 7, 8, 9]],
                )
                or not np.array_equal(
                    solved_bus[:, [0, 2, 3, 4, 5, 9]], bus_rows[:, [0, 2, 3, 4, 5, 9]]
                )
            ):
                raise ValueError(
                    "solved case must retain input device ordering and parameters"
                )
            gen_power = {
                gen.id: Power(p_mw=row[1], q_mvar=row[2])
                for gen, row in zip(generators, solved_gen, strict=True)
                if gen.in_service
            }
            injection = {
                bid: complex(-row[2], -row[3]) for bid, row in zip(bus_ids, solved_bus)
            }
            for gen in generators:
                if gen.id in gen_power:
                    p = gen_power[gen.id]
                    injection[gen.bus] += complex(p.p_mw, p.q_mvar)
            snapshot = GridSnapshot(
                time_s=0,
                source="simulation",
                converged=_success(result.get("success")),
                buses={
                    bid: BusState(
                        vm_pu=row[7],
                        va_rad=math.radians(row[8]),
                        p_mw=injection[bid].real,
                        q_mvar=injection[bid].imag,
                        effective_kind=kinds[_integer(row[1])],
                    )
                    for bid, row in zip(bus_ids, solved_bus, strict=True)
                    if row[1] != 4
                },
                branches={
                    branch.id: BranchFlow(
                        from_end=Power(p_mw=row[13], q_mvar=row[14]),
                        to_end=Power(p_mw=row[15], q_mvar=row[16]),
                        loading_fraction=max(
                            abs(complex(*row[13:15])), abs(complex(*row[15:17]))
                        )
                        / branch.rate_mva
                        if branch.rate_mva is not None and branch.in_service
                        else None,
                    )
                    for branch, row in zip(branches, solved_branch, strict=True)
                },
                generators=gen_power,
            )
        groups = {"solver_result_source": result_source} if result_source else {}
        return Sample(
            id=case_id,
            case=case,
            condition=condition,
            snapshot=snapshot,
            origin=origin(case_id),
            groups=groups,
        )


def _success(value) -> bool | None:
    if value is None:
        return None
    parsed = _integer(float(value))
    if parsed not in {0, 1}:
        raise ValueError("MATPOWER success must be 0 or 1")
    return bool(parsed)


def _rows(values, width, name):
    rows = np.asarray(values, dtype=float)
    if not rows.size:
        return np.empty((0, width))
    rows = np.atleast_2d(rows)
    if rows.ndim != 2 or rows.shape[1] < width or not np.isfinite(rows).all():
        raise ValueError(f"invalid MATPOWER {name} matrix")
    return rows


def _integer(value):
    if int(value) != value:
        raise ValueError("expected integer MATPOWER code")
    return int(value)


def _bus_id(value):
    return f"bus:{_integer(value)}"

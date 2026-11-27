"""Read-only adapter for ACCFMLab's documented numeric interchange (schemas 1–2)."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from scipy.io import loadmat

from .accfm_states import MATRIX_NAMES, Observations, initial_devices, numeric, row_ids
from .adapters import MatpowerAdapter
from .data import canonical_bytes, file_sha256
from .domain import InitialFault, Sample, SimulationProvenance, Trajectory

CORE_FILES = ("metadata.json", "events.jsonl", "numeric.mat")
SIGNED_FILES = ("record.mat", *CORE_FILES, "nodes.csv", "edges.csv")
COLUMNS = {
    "bus_number": 1,
    "bus_type": 2,
    "bus_pd": 3,
    "bus_qd": 4,
    "bus_vm": 8,
    "bus_va": 9,
    "branch_from": 1,
    "branch_to": 2,
    "branch_status": 11,
    "branch_pq": [14, 15, 16, 17],
    "gen_bus": 1,
    "gen_status": 8,
    "gen_pq": [2, 3],
}
PF_RETURNS = {"ac_pf", "verification_pf"}
LOSS_KEYS = (
    "ls_total",
    "lost_mw",
    "initial_bus_lost_mw",
    "ls_ufls",
    "ls_uvls",
    "ls_vcls",
    "ls_opf",
    "ls_other",
    "n_off",
    "n_secondary",
    "pf_count",
)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _hash(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _folder(path: Path) -> Path:
    return path.parent if path.is_file() and path.name == "metadata.json" else path


def _verify(folder, metadata):
    ref = metadata.get("plan")
    if metadata["schema_version"] == 1:
        return None
    checksum = _json(folder / "checksums.json")
    entries = {item["name"]: item for item in checksum["files"]}
    if (
        checksum["version"] != 1
        or set(entries) != set(SIGNED_FILES)
        or len(checksum["files"]) != len(SIGNED_FILES)
        or not ref
        or checksum["scenario_id"] != metadata["scenario"]["id"]
        or checksum["plan_sha256"] != ref["sha256"]
        or (ref["mat"], ref["json"]) != ("../plan.mat", "../plan.json")
    ):
        raise ValueError("invalid AC-CFM checksum or plan reference")
    for name, entry in entries.items():
        path = folder / name
        if (
            path.stat().st_size != entry["bytes"]
            or file_sha256(path) != entry["sha256"]
        ):
            raise ValueError(f"AC-CFM checksum mismatch: {name}")
    plan_mat, plan_json = folder.parent / "plan.mat", folder.parent / "plan.json"
    if not plan_mat.exists() and not plan_json.exists():
        return None
    if (
        file_sha256(plan_mat) != ref["sha256"]
        or file_sha256(plan_json) != ref["json_sha256"]
    ):
        raise ValueError("AC-CFM plan checksum mismatch")
    plan = _json(plan_json)
    cases = plan["manifest"]
    if isinstance(cases, dict):
        cases = [cases]
    related = [entry for entry in cases if entry["id"] == metadata["scenario"]["id"]]
    if (
        plan["plan_sha256"] != ref["sha256"]
        or related != [metadata["scenario"]]
        or plan["environment"]["case_sha256"] != metadata["case_sha256"]
    ):
        raise ValueError("AC-CFM plan disagrees with the scenario")
    return plan


@dataclass(frozen=True)
class AcCfmAdapter:
    frequency_hz: float

    def source_files(self, path: Path) -> tuple[Path, ...]:
        folder = _folder(path)
        schema = _json(folder / "metadata.json")["schema_version"]
        if schema == 2:
            paths = [folder / name for name in (*SIGNED_FILES, "checksums.json")]
            paths.extend(
                p
                for name in ("plan.mat", "plan.json")
                if (p := folder.parent / name).is_file()
            )
        else:
            paths = [folder / name for name in CORE_FILES]
            paths.extend(
                folder / name
                for name in ("record.mat", "nodes.csv", "edges.csv")
                if (folder / name).is_file()
            )
        return tuple(paths)

    def load(self, path: Path) -> tuple[Sample, ...]:
        folder = _folder(path)
        meta = _json(folder / "metadata.json")
        if meta["schema_version"] not in {1, 2} or meta.get(
            "observations_version", 1
        ) not in {1, 2, 3}:
            raise ValueError("unsupported AC-CFM schema or observation version")
        if any(
            meta["columns_1based"].get(name) != columns
            for name, columns in COLUMNS.items()
        ):
            raise ValueError("unknown AC-CFM MATPOWER column mapping")
        plan = _verify(folder, meta)
        flags = []
        if meta["schema_version"] == 1:
            flags.append("legacy_without_published_checksums")
        elif plan is None:
            flags.append("unavailable_frozen_plan")
        data = loadmat(folder / "numeric.mat")
        journal = [
            json.loads(line)
            for line in (folder / "events.jsonl")
            .read_text(encoding="utf-8-sig")
            .splitlines()
        ]
        if [row["sequence"] for row in journal] != list(range(1, len(journal) + 1)):
            raise ValueError("non-contiguous AC-CFM event sequence")
        case_hash = meta["case_sha256"]
        scenario = meta["scenario"]
        summary = meta["summary"]
        declared_plan = (meta.get("plan") or {}).get("sha256")
        mat_hash = file_sha256(folder / "numeric.mat")
        condition_hash = _hash(
            {
                "case": case_hash,
                "base_mva": meta["base_mva"],
                "pre": {
                    name: [
                        [numeric(value) for value in row[:width]]
                        for row in data[f"pre_{name}"]
                    ]
                    for name, width in (("bus", 13), ("gen", 10), ("branch", 13))
                },
            }
        )
        raw = {
            "version": "2",
            "baseMVA": meta["base_mva"],
            **{
                key: data[f"pre_{key}"][:, :width].copy()
                for key, width in (("bus", 13), ("gen", 10), ("branch", 13))
            },
        }
        # GridCase models rate A. Emergency ratings may have documented infinity in the export.
        raw["branch"][:, 6:8] = 0
        initial = MatpowerAdapter(self.frequency_hz).from_mapping(
            f"accfm:{case_hash}",
            raw,
            str(folder.resolve()),
            mat_hash,
        )
        case = initial.case
        fault = initial_devices(case, scenario["fault"])
        fault_id = _hash([case_hash, sorted(fault)])
        physical_group = _hash([condition_hash, fault_id])
        episode_id = "accfm:" + _hash(
            [declared_plan or mat_hash, scenario["id"], scenario["seed"]]
        )
        state = Observations(case, data)
        if not journal:
            flags.append("missing_event_journal")
        if not any(row["stage"] == "after_initial" for row in journal):
            flags.append("missing_after_initial")
        known_actions = {"OL", "OFGS", "ULGT", "XL", "UFLS", "UVLS", "VC", "SH", "OPF"}
        unknown = {
            row["detail"].get("type", "missing")
            for row in journal
            if row["stage"] == "action"
        } - known_actions
        flags.extend(
            f"unmapped_protection_action:{action}" for action in sorted(unknown)
        )
        if summary["status"] == "review_ledger":
            flags.append("ledger_requires_review")
        matrix_sets = {}
        if meta["record_states"]:
            for name in MATRIX_NAMES:
                matrix_sets[name] = data[f"state_{name}"].ravel()
                if len(matrix_sets[name]) != len(journal):
                    raise ValueError(
                        f"{name} snapshots disagree with AC-CFM event count"
                    )
        else:
            flags.append("snapshots_not_recorded")
        pre = {name: data[f"pre_{name}"] for name in MATRIX_NAMES}
        all_rows = {name: list(range(len(pre[name]))) for name in MATRIX_NAMES}
        frames = [state.snapshot(0, pre, all_rows, stage="pre_operating_point")]
        events = []
        for row in journal:
            seq = row["sequence"]
            mappings = {
                name: row_ids(row[f"{name}_rows"], len(pre[name]))
                for name in MATRIX_NAMES
            }
            events.extend(state.actions(meta["initial"], row, episode_id, fault))
            matrices = {name: items[seq - 1] for name, items in matrix_sets.items()}
            converged = None
            if row["stage"] in PF_RETURNS:
                converged = row["detail"].get("success")
                if converged is None:
                    flags.append("missing_pf_success_flag")
                elif type(converged) is not bool:
                    raise ValueError("AC-CFM PF success flag must be logical")
            frames.append(
                state.snapshot(
                    seq,
                    matrices,
                    mappings,
                    stage=row["stage"],
                    converged=converged,
                    journal=row,
                )
            )
        available = meta["result_available"]
        terminal = None
        if available:
            for name in MATRIX_NAMES:
                if row_ids(data[f"{name}_id"], len(pre[name])) != all_rows[name]:
                    raise ValueError(
                        f"terminal AC-CFM {name} IDs differ from original order"
                    )
            terminal = Observations(case, data).snapshot(
                len(journal),
                {k: data[k] for k in MATRIX_NAMES},
                all_rows,
                stage="terminal",
            )
        else:
            flags.append("terminal_unavailable")
        if any(frame.converged is False for frame in frames) or summary.get(
            "has_solver_failure"
        ):
            flags.append("nonconverged_pf_encountered")
        if summary["status"] not in {
            "completed_model",
            "review_ledger",
            "model_opf_trip",
        }:
            flags.append("incomplete_simulation")
        outcomes = {
            key: summary[key]
            for key in LOSS_KEYS
            if available and isinstance(summary.get(key), (int, float))
        }
        config = (
            {}
            if plan is None
            else {
                key: plan[key]
                for key in (
                    "config",
                    "settings",
                    "environment",
                    "operating_point_audit",
                    "seed_semantics",
                )
            }
        )
        sample = Sample(
            id=episode_id,
            case=case,
            condition=initial.condition.model_copy(update={"id": condition_hash}),
            origin=initial.origin.model_copy(update={"raw_id": episode_id}),
            initial_fault=InitialFault(id=fault_id, device_ids=fault),
            trajectory=Trajectory(
                id=episode_id,
                frames=tuple(frames),
                events=tuple(events),
                results=outcomes,
                time_axis="journal_step",
                terminal=terminal,
            ),
            simulation=SimulationProvenance(
                simulator="AC-CFM",
                schema_version=meta["schema_version"],
                observation_version=meta.get("observations_version"),
                scenario_id=str(scenario["id"]),
                seed=scenario["seed"],
                case_sha256=case_hash,
                plan_sha256=declared_plan,
                status=summary["status"],
                load_scale=meta["load_scale"],
                states_recorded=meta["record_states"],
                terminal_available=available,
                configuration=config,
                summary=summary,
                quality_flags=tuple(sorted(set(flags))),
            ),
            groups={
                "source_group": physical_group,
                "initial_fault": fault_id,
                "operating_condition": condition_hash,
            },
        )
        return (sample,)

"""Audit a preselected AC-CFM archive without retaining all trajectories in memory."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from audit_accfm_research import cascade_counts

from gridml.accfm import AcCfmAdapter
from gridml.data import DatasetStore, write_json
from gridml.experiment_data import read_config
from gridml.task_inputs import event_quality, has_controlled_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-workspace", type=Path, required=True)
    parser.add_argument("--development-version", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--frequency", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("provide a new evidence output path")
    torch.set_num_threads(1)
    development = DatasetStore(args.development_workspace).manifest(
        args.development_version
    )["samples"]
    conditions = {row["condition"]["id"] for row in development}
    faults = {
        tuple(row["initial_fault"]["device_ids"])
        for row in development
        if row["initial_fault"]
    }
    del development
    plan = json.loads((args.archive / "plan.json").read_text(encoding="utf-8-sig"))
    entries = plan["manifest"]
    entries = [entries] if isinstance(entries, dict) else entries
    folders = [args.archive / f"scenario_{entry['id']:06}" for entry in entries]
    if not folders or len(set(folders)) != len(folders):
        parser.error(
            "the holdout plan must list distinct completed scenario directories"
        )
    adapter = AcCfmAdapter(args.frequency)
    config = read_config(
        Path(__file__).resolve().parents[1] / "configs/cascade-research.yaml"
    )
    exclusions, counts = Counter(), Counter()
    independent, present_conditions, seen = [], set(), set()
    for index, folder in enumerate(folders, 1):
        (sample,) = adapter.load(folder)
        if sample.simulation.plan_sha256 != plan["plan_sha256"]:
            raise ValueError(f"scenario is not linked to the holdout plan: {folder}")
        observed_fault = sample.initial_fault.device_ids
        identity = (sample.condition.id, observed_fault)
        if identity in seen:
            raise ValueError(f"duplicate physical scenario in holdout plan: {folder}")
        seen.add(identity)
        issues = event_quality(sample)
        if sample.condition.id in conditions:
            exclusions["development_operating_condition"] += 1
        elif observed_fault in faults:
            exclusions["development_initial_fault"] += 1
        elif (
            issues
            or not sample.simulation.states_recorded
            or has_controlled_protocol(sample)
        ):
            exclusions.update(issues or ("not_a_traced_natural_trial",))
        else:
            row = cascade_counts(sample, config)
            present_conditions.add(sample.condition.id)
            independent.append(
                {
                    "scenario": str(folder.resolve()),
                    "sample": sample.id,
                    "condition": sample.condition.id,
                    "initial_fault": observed_fault,
                    "labels": dict(row),
                }
            )
            counts.update(row)
        if index % 25 == 0:
            print(f"{index}/{len(folders)} signed scenarios audited", flush=True)
    positive_groups = sum(item["labels"].get("positive", 0) > 0 for item in independent)
    negative_groups = sum(item["labels"].get("negative", 0) > 0 for item in independent)
    report = {
        "development_version": args.development_version,
        "holdout_plan_sha256": plan["plan_sha256"],
        "selection": "entire frozen holdout, excluding development conditions and exact initial faults",
        "holdout_plan_size": len(folders),
        "eligible_scenarios": len(independent),
        "excluded_scenarios": len(folders) - len(independent),
        "eligible_conditions": sorted(present_conditions),
        "exclusions": dict(exclusions),
        "cascade_labels": dict(counts),
        "positive_scenarios": positive_groups,
        "negative_scenarios": negative_groups,
        "passes_class_support": min(positive_groups, negative_groups)
        >= config.min_event_class_groups,
        "scenarios": independent,
    }
    write_json(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()

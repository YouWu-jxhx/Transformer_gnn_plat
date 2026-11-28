"""Audit all eligible verified scenarios in an existing AC-CFM archive."""

import argparse
import json
from collections import Counter
from pathlib import Path

from gridml.accfm import AcCfmAdapter
from gridml.data import DatasetStore, write_json
from gridml.experiment_data import prepare, read_config
from gridml.experiments import run
from gridml.pf_stages import power_flow_stages
from gridml.physics import validate_ac
from gridml.task_inputs import event_quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--frequency", type=float, required=True)
    parser.add_argument("--cascade-epochs", type=int, default=0)
    args = parser.parse_args()
    if not all((args.archive / name).is_file() for name in ("plan.json", "plan.mat")):
        raise ValueError("research audit requires a frozen plan and signed scenarios")
    available = sorted(
        folder
        for folder in args.archive.iterdir()
        if folder.is_dir() and (folder / "metadata.json").is_file()
    )
    sources = [
        folder
        for folder in available
        if json.loads((folder / "metadata.json").read_text(encoding="utf-8-sig")).get(
            "schema_version"
        )
        == 2
    ]
    if args.cascade_epochs < 0:
        raise ValueError("cascade epochs must be nonnegative")
    adapter = AcCfmAdapter(args.frequency)
    store = DatasetStore(args.workspace)
    version = store.ingest(
        sources,
        adapter,
        {"selection": "all archived scenarios with metadata under signed plan"},
    )
    episodes = store.load(version)
    eligible = [
        s for s in episodes if not event_quality(s) and s.simulation.states_recorded
    ]
    report = {
        "dataset": version,
        "signed_scenarios": len(episodes),
        "unsigned_legacy_directories": [
            folder.name for folder in available if folder not in sources
        ],
        "event_eligible_episodes": len(eligible),
        "event_exclusions": dict(
            Counter(reason for s in episodes for reason in event_quality(s))
        ),
        "initial_fault_groups": len({s.initial_fault.id for s in eligible}),
        "operating_conditions": len({s.condition.id for s in episodes}),
        "load_multipliers": dict(
            Counter(str(s.simulation.load_scale) for s in episodes)
        ),
        "maximum_generation_distribution": dict(
            Counter(
                str(max((frame.generation or 0) for frame in s.trajectory.frames))
                for s in episodes
            )
        ),
    }
    passes = Counter()
    stages = Counter()
    per_episode = {}
    fingerprints = set()
    for sample in episodes:
        candidate = power_flow_stages(sample)
        per_episode[sample.id] = len(candidate)
        for row in candidate:
            origin = row.power_flow_origin
            stages[f"{origin.stage}/generation:{origin.generation}"] += 1
            fingerprints.add(origin.input_fingerprint)
            for check in validate_ac(row.case, row.condition, row.snapshot):
                outcome = str(check.passed) if check.applicable else "inapplicable"
                passes[f"{check.name}/{outcome}"] += 1
    report.update(
        pf_pairs=sum(stages.values()),
        pf_pairs_by_stage=stages,
        pf_pairs_by_episode=per_episode,
        pf_exact_input_count=len(fingerprints),
        pf_reference_checks=passes,
    )
    configs = Path(__file__).resolve().parents[1] / "configs"
    try:
        prepare(episodes, read_config(configs / "power-flow-research.yaml"))
    except ValueError as error:
        report["pf_training_partition_error"] = str(error)
    write_json(args.workspace / "audit.json", report)
    if args.cascade_epochs:
        config = read_config(configs / "cascade-research.yaml").model_copy(
            update={"epochs": args.cascade_epochs}
        )
        path, experiment = run(
            args.workspace, version, config, run_id="cascade-archive"
        )
        report.update(
            cascade_experiment=str(path),
            cascade_evaluation=experiment["cascade_evaluation"],
        )
        write_json(args.workspace / "audit.json", report)
    print(args.workspace / "audit.json")


if __name__ == "__main__":
    main()

"""Audit all eligible verified scenarios in an existing AC-CFM archive."""

import argparse
import json
from collections import Counter
from pathlib import Path

from gridml.accfm import AcCfmAdapter
from gridml.data import DatasetStore, write_json
from gridml.experiment_data import prepare, read_config, window_starts
from gridml.experiments import run
from gridml.pf_stages import power_flow_stages
from gridml.physics import validate_ac
from gridml.risk import BranchExposure
from gridml.task_inputs import PF_STAGES, event_quality, fault_input_frame
from gridml.tasks import labels_for


def cascade_counts(sample, config):
    row = Counter()
    risk = BranchExposure(sample)
    for start in window_starts(sample, config):
        target = labels_for(
            sample,
            "cascade",
            history=config.history,
            horizon=config.horizon,
            window_start=start,
            partial=config.partial_targets,
            risk=risk,
        )["events"]
        positive = int(target.values[target.mask].sum())
        valid = int(target.mask.sum())
        row.update(
            positive=positive,
            negative=valid - positive,
            unknown=target.values.numel() - valid,
            windows=1,
            windows_with_labels=int(valid > 0),
        )
    return row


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
    pf_rejections = {}
    post_rejections = {}
    post_admitted = {}
    residual_max = {}
    pf_inputs = 0
    for sample in episodes:
        pf_inputs += sum(f.stage in PF_STAGES for f in sample.trajectory.frames)
        candidate = power_flow_stages(sample, exclusions=pf_rejections)
        try:
            post = fault_input_frame(sample, "post_contingency", post_input="solved")
        except ValueError as error:
            post_rejections[sample.simulation.scenario_id] = str(error)
        else:
            post_admitted[sample.simulation.scenario_id] = {
                "stage": post.stage,
                "coordinate": post.time_s,
                "bus_voltage_setpoints": len(post.voltage_setpoints),
                "generator_voltage_setpoints": len(post.generator_voltage_setpoints),
                "observed_shunts": len(post.shunt_admittances),
                "attested_static_shunts": len(post.static_shunts),
            }
        per_episode[sample.id] = len(candidate)
        for row in candidate:
            origin = row.power_flow_origin
            stages[f"{origin.stage}/generation:{origin.generation}"] += 1
            fingerprints.add(origin.input_fingerprint)
            for check in validate_ac(row.case, row.condition, row.snapshot):
                outcome = str(check.passed) if check.applicable else "inapplicable"
                passes[f"{check.name}/{outcome}"] += 1
                if check.maximum_error is not None:
                    residual_max[check.name] = max(
                        residual_max.get(check.name, 0), check.maximum_error
                    )
    report.update(
        pf_pairs=sum(stages.values()),
        pf_pairs_by_stage=stages,
        pf_pairs_by_episode=per_episode,
        pf_exact_input_count=len(fingerprints),
        pf_reference_checks=passes,
        pf_reference_maximum_errors=residual_max,
        pf_input_candidates=pf_inputs,
        pf_excluded_inputs=pf_inputs - sum(stages.values()),
        pf_unsupported_mode_transitions={
            key: value
            for key, value in pf_rejections.items()
            if value.startswith("unsupported PF bus mode")
        },
        pf_rejections=pf_rejections,
        pf_rejection_counts=dict(
            Counter(
                "unsupported_bus_mode"
                if value.startswith("unsupported PF bus mode")
                else value.split(":", 1)[0]
                for value in pf_rejections.values()
            )
        ),
        post_solved_admitted=post_admitted,
        post_solved_rejections=post_rejections,
    )
    configs = Path(__file__).resolve().parents[1] / "configs"
    try:
        prepare(episodes, read_config(configs / "power-flow-research.yaml"))
    except ValueError as error:
        report["pf_training_partition_error"] = str(error)
    config = read_config(configs / "cascade-research.yaml")
    labels = Counter()
    by_episode = {}
    for sample in eligible:
        row = cascade_counts(sample, config)
        by_episode[sample.id] = dict(row)
        labels.update(row)
    report.update(
        cascade_labels=dict(labels),
        cascade_labels_by_episode=by_episode,
        cascade_positive_episodes=sum(
            row.get("positive", 0) > 0 for row in by_episode.values()
        ),
        cascade_episodes_with_labels=sum(
            row.get("windows_with_labels", 0) > 0 for row in by_episode.values()
        ),
    )
    write_json(args.workspace / "audit.json", report)
    if args.cascade_epochs:
        config = config.model_copy(update={"epochs": args.cascade_epochs})
        try:
            path, experiment = run(
                args.workspace, version, config, run_id="cascade-archive"
            )
        except ValueError as error:
            if not any(
                reason in str(error)
                for reason in (
                    "partition has no eligible windows",
                    "insufficient verified event support",
                )
            ):
                raise
            report["cascade_partition_error"] = str(error)
        else:
            report.update(
                cascade_experiment=str(path),
                cascade_evaluation=experiment["cascade_evaluation"],
                cascade_split={
                    key: len(experiment["split"][key])
                    for key in ("train", "validation", "test")
                },
            )
        write_json(args.workspace / "audit.json", report)
    print(args.workspace / "audit.json")


if __name__ == "__main__":
    main()

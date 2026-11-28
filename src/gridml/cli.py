"""Command line for data ingress, acceptance workflows and experiments."""

import argparse
import json
import logging
from pathlib import Path

from .accfm import AcCfmAdapter
from .adapters import CanonicalAdapter, MatpowerAdapter
from .data import DatasetStore, quality, write_json
from .experiment_data import ExperimentConfig, read_config
from .experiments import compare_runs, environment, run
from .fixtures import generate
from .inference import infer
from .research_labels import (
    ConsequenceProtocol,
    ExposureProtocol,
    InterventionPair,
    aggregate_susceptibility,
    paired_criticality,
)


def _parser():
    parser = argparse.ArgumentParser(prog="gridml", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("environment")
    ingest = commands.add_parser("ingest")
    ingest.add_argument("--workspace", type=Path, required=True)
    ingest.add_argument(
        "--adapter", choices=("canonical", "matpower", "ac-cfm"), default="canonical"
    )
    ingest.add_argument(
        "--frequency", type=float, help="required for MATPOWER and AC-CFM input"
    )
    ingest.add_argument("files", type=Path, nargs="+")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--workspace", type=Path, required=True)
    inspect.add_argument("version")
    inspect.add_argument("--history", type=int)
    inspect.add_argument("--horizon", type=int)
    inspect.add_argument("--minimum-window-coverage", type=float)
    labels = commands.add_parser("research-labels")
    labels.add_argument("--workspace", type=Path, required=True)
    labels.add_argument("--dataset", required=True)
    labels.add_argument(
        "--kind", choices=("susceptibility", "criticality"), required=True
    )
    labels.add_argument("--protocol", type=Path, required=True)
    for name in ("run", "compare"):
        experiment = commands.add_parser(name)
        experiment.add_argument("--workspace", type=Path, required=True)
        experiment.add_argument("--dataset", required=True)
        experiment.add_argument("--config", type=Path, required=True)
        if name == "run":
            experiment.add_argument("--run-id")
            experiment.add_argument("--resume", action="store_true")
            experiment.add_argument(
                "--allow-source-change",
                action="store_true",
                help="resume a compatible checkpoint across a recorded source revision",
            )
            experiment.add_argument("--probe", action="store_true")
        else:
            experiment.add_argument("--models", nargs="+", required=True)
            experiment.add_argument("--seeds", nargs="+", type=int, required=True)
    prediction = commands.add_parser("predict")
    prediction.add_argument("--workspace", type=Path, required=True)
    prediction.add_argument("--dataset", required=True)
    prediction.add_argument("--checkpoint", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    demo = commands.add_parser("demo")
    demo.add_argument("--workspace", type=Path, required=True)
    demo.add_argument("--epochs", type=int, default=12)
    demo.add_argument("--count", type=int, default=64)
    demo.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser


def demo(workspace, count, epochs, device):
    raw = workspace / "datasets" / "raw" / f"gridml-fixtures-v1-n{count}"
    analytic, synthetic = generate(raw, count=count)
    store = DatasetStore(workspace)
    versions = [
        store.ingest([source], CanonicalAdapter(), {"fixture": source.stem, "seed": 41})
        for source in (analytic, synthetic)
    ]
    specs = [
        (versions[0], "power_flow", "graphsage", "random", {}),
        (
            versions[1],
            "fault_prediction",
            "transformer",
            "network_case",
            {"fault_window_seconds": 5},
        ),
        (
            versions[1],
            "fault_identification",
            "mlp",
            "network_case",
            {"observation_seconds": 0.25, "observation_sources": ("synthetic-sensor",)},
        ),
        (versions[1], "susceptibility", "graphsage", "operating_condition", {}),
        (versions[1], "criticality", "mlp", "network_case", {}),
        (versions[1], "cascade", "temporal", "episode", {}),
    ]
    summaries = []
    for version, task, model, strategy, extra in specs:
        config = ExperimentConfig(
            task=task,
            model=model,
            strategy=strategy,
            epochs=epochs,
            device=device,
            deterministic=device == "cpu",
            description="analytical or synthetic offline acceptance",
            **extra,
        )
        path, record = run(workspace, version, config, probe=task == "fault_prediction")
        summaries.append(
            {
                "task": task,
                "model": model,
                "run": str(path),
                "dataset": version,
                "loss": record["test_loss"],
            }
        )
    report = workspace / "demo-summary.json"
    write_json(report, summaries)
    return report


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parser().parse_args(argv)
    try:
        if args.command == "environment":
            print(json.dumps(environment(), indent=2))
        elif args.command == "ingest":
            if args.adapter != "canonical" and args.frequency is None:
                raise ValueError(
                    "--frequency is required for MATPOWER and AC-CFM input"
                )
            adapters = {"matpower": MatpowerAdapter, "ac-cfm": AcCfmAdapter}
            adapter = (
                CanonicalAdapter()
                if args.adapter == "canonical"
                else adapters[args.adapter](args.frequency)
            )
            version = DatasetStore(args.workspace).ingest(
                args.files,
                adapter,
                {"adapter": args.adapter, "frequency_hz": args.frequency},
            )
            print(version)
        elif args.command == "inspect":
            store = DatasetStore(args.workspace)
            manifest = store.manifest(args.version)
            if (
                args.history is not None
                or args.horizon is not None
                or args.minimum_window_coverage is not None
                or "coverage_version" not in manifest["quality"]
            ):
                manifest["quality"] = quality(
                    store.load(args.version),
                    history=2 if args.history is None else args.history,
                    horizon=2 if args.horizon is None else args.horizon,
                    minimum_coverage=args.minimum_window_coverage or 0.0,
                )
            print(
                json.dumps(
                    {key: value for key, value in manifest.items() if key != "samples"},
                    indent=2,
                )
            )
        elif args.command == "research-labels":
            store = DatasetStore(args.workspace)
            source = store.manifest(args.dataset)
            samples = store.load(args.dataset)
            spec = json.loads(args.protocol.read_text(encoding="utf-8-sig"))
            audit = {}
            if args.kind == "susceptibility":
                labeled, audit = aggregate_susceptibility(
                    samples, ExposureProtocol.model_validate(spec)
                )
            else:
                labeled = paired_criticality(
                    samples,
                    [InterventionPair.model_validate(p) for p in spec["pairs"]],
                    ConsequenceProtocol.model_validate(spec["protocol"]),
                )
            if not labeled:
                raise ValueError(
                    f"protocol produced no eligible labeled samples: {audit}"
                )
            print(
                store.save(
                    labeled,
                    raw=source["raw"],
                    config={
                        "parent_dataset": args.dataset,
                        "research_labels": args.kind,
                        "protocol": spec,
                        "exclusions": audit,
                    },
                )
            )
        elif args.command == "run":
            if args.resume and not args.run_id:
                raise ValueError("--resume requires --run-id")
            result, _ = run(
                args.workspace,
                args.dataset,
                read_config(args.config),
                run_id=args.run_id,
                resume=args.resume,
                probe=args.probe,
                allow_source_change=args.allow_source_change,
            )
            print(result)
        elif args.command == "compare":
            print(
                compare_runs(
                    args.workspace,
                    args.dataset,
                    read_config(args.config),
                    args.models,
                    args.seeds,
                )
            )
        elif args.command == "predict":
            if args.output.exists():
                raise ValueError("prediction output already exists")
            rows = list(
                infer(args.workspace, args.dataset, args.checkpoint, device=args.device)
            )
            write_json(args.output, rows)
            print(args.output)
        elif args.command == "demo":
            print(demo(args.workspace, args.count, args.epochs, args.device))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

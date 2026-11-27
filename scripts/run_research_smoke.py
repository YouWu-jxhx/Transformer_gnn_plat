"""Run the new model and research configurations on declared acceptance fixtures."""

import argparse
from pathlib import Path

import torch

from gridml.adapters import CanonicalAdapter
from gridml.data import DatasetStore, write_json
from gridml.experiment_data import read_config
from gridml.experiments import run
from gridml.fixtures import generate
from gridml.inference import infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but unavailable")
    if (args.workspace / "summary.json").exists():
        raise ValueError("choose a new workspace for this smoke suite")
    configs = Path(__file__).resolve().parents[1] / "configs"
    analytic, synthetic = generate(args.workspace / "datasets/raw", count=args.count)
    store = DatasetStore(args.workspace)
    static = store.ingest([analytic], CanonicalAdapter())
    temporal = store.ingest([synthetic], CanonicalAdapter())
    recipes = {
        "edge-gnn": (static, "power-flow-edge-gnn.yaml"),
        "event-temporal": (temporal, "cascade-event-temporal.yaml"),
        "hetero": (static, "power-flow-hetero.yaml"),
        "physics": (static, "power-flow-physics.yaml"),
        "probe": (static, "transformer-power-flow-probes.yaml"),
    }
    reports = {}
    for name, (version, recipe) in recipes.items():
        config = read_config(configs / recipe)
        config = type(config).model_validate(
            {
                **config.model_dump(),
                "epochs": args.epochs,
                "device": args.device,
                "deterministic": args.device == "cpu",
            }
        )
        path, report = run(args.workspace, version, config, run_id=name)
        rows = list(
            infer(args.workspace, version, path / "best.pt", device=args.device)
        )
        if not rows or any(r["eligible"] and r["prediction"] is None for r in rows):
            raise ValueError(f"inference output is incomplete for {name}")
        reports[name] = {
            "result": str(path),
            "test_loss": report["test_loss"],
            "steps": report["global_step"],
            "inference_rows": len(rows),
        }
    write_json(args.workspace / "summary.json", reports)
    print(args.workspace / "summary.json")


if __name__ == "__main__":
    main()

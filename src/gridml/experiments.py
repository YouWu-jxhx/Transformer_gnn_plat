"""Local training, checkpoint restoration, and comparisons."""

import csv
import hashlib
import importlib.metadata
import logging
import math
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from scipy.stats import t as student_t

from . import __version__
from .data import DatasetStore, quality, write_json
from .event_evaluation import (
    choose_threshold,
    criticality_report,
    event_report,
    fault_operating_point,
    fault_prediction_report,
)
from .experiment_data import (
    ExperimentConfig,
    checkpoint_config,
    experiment_model,
    prepare,
    task_samples,
)
from .experiment_outputs import export_outputs, physics_summary
from .probe_pipeline import run_probes
from .tasks import FAULT_TARGET_CONTRACT, PF_TARGET_CONTRACT, fit_pf_scales, task_for
from .training import TrainingEngine, seed_everything

logger = logging.getLogger(__name__)


def environment() -> dict:
    packages = {}
    for name in (
        "gridml",
        "numpy",
        "scipy",
        "torch",
        "torch-geometric",
        "pydantic",
        "pyyaml",
        "pytest",
        "h5py",
        "pyarrow",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    def git(*args):
        try:
            return subprocess.run(
                ["git", *args],
                cwd=Path(__file__).resolve().parents[2],
                capture_output=True,
                text=True,
                check=True,
                timeout=8,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    packages["gridml"] = packages["gridml"] or __version__
    package_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    project_root = package_root.parents[1]
    files = sorted(package_root.glob("*.py"))
    files.extend(
        path
        for name in ("pyproject.toml", "uv.lock")
        if (path := project_root / name).is_file()
    )
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "source_sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name()
        if torch.cuda.is_available()
        else None,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": git("status", "--porcelain"),
    }


def run(
    workspace: Path,
    version: str,
    config: ExperimentConfig,
    *,
    run_id: str | None = None,
    resume: bool = False,
    probe: bool = False,
    solver=None,
    allow_source_change: bool = False,
    selection_only: bool = False,
):
    if allow_source_change and not resume:
        raise ValueError("source migration applies only when resuming")
    probe = probe or config.probes is not None
    if (
        probe
        and config.probes is None
        and config.task not in {"fault_prediction", "fault_identification"}
    ):
        raise ValueError("the built-in probe requires a static binary fault task")
    run_id = run_id or f"{config.task}-{uuid4().hex[:12]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("invalid experiment ID")
    directory = workspace / "experiments" / run_id
    if resume and not (directory / "last.pt").is_file():
        raise ValueError("resume requires an existing last.pt checkpoint")
    started = time.perf_counter()
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but unavailable")
    torch.set_num_threads(config.cpu_threads)
    torch.use_deterministic_algorithms(config.deterministic)
    seed_everything(config.seed)
    samples = DatasetStore(workspace).load(version)
    dataset_quality = quality(
        samples,
        history=config.history,
        horizon=config.horizon,
        minimum_coverage=config.minimum_window_coverage,
        feature_coverage=config.feature_coverage,
    )
    diagnostics = {}
    split, scaler, train, validation, test = prepare(
        samples, config, diagnostics=diagnostics
    )
    task = task_for(
        config.task,
        config.horizon,
        physics=config.physics,
        pf_objective=config.pf_objective,
        pos_weight=config.pos_weight,
        focal_gamma=config.focal_gamma,
    )
    scales = (
        fit_pf_scales(train(0), task.fields) if config.task == "power_flow" else None
    )
    if scales is not None:
        from dataclasses import replace

        task = replace(task, scales=scales)
    model = experiment_model(config, task).to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.55)
    engine = TrainingEngine(
        model,
        task,
        optimizer,
        scheduler=scheduler,
        device=config.device,
        amp=config.amp,
        max_norm=config.gradient_clip,
    )
    provenance = environment()
    target_contract = {
        "power_flow": PF_TARGET_CONTRACT,
        "cascade": "direct_branch_trip_exposure_v4",
        "fault_prediction": FAULT_TARGET_CONTRACT,
        "susceptibility": "verified_branch_exposure_v5",
        "criticality": "verified_history_intervention_v3",
    }.get(config.task)
    context = {
        **({"target_contract": target_contract} if target_contract else {}),
        "run_id": run_id,
        "dataset": version,
        "source_sha256": provenance["source_sha256"],
        "config": config.model_dump(mode="json", exclude={"epochs"}),
        "split": split.model_dump(mode="json"),
        "preprocessing": scaler.parameters(),
        **({"target_scales": scales} if scales is not None else {}),
    }
    resumed_epoch = None
    migrated_source = None
    if resume:
        checkpoint = directory / "last.pt"
        expected = context
        if allow_source_change:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)[
                "context"
            ]
            if saved.get("target_contract") != target_contract:
                raise ValueError(
                    "training target contract differs; resume at the original source revision or start a new experiment"
                )
            upgraded = dict(saved)
            upgraded["config"] = checkpoint_config(saved["config"]).model_dump(
                mode="json", exclude={"epochs"}
            )
            upgraded["source_sha256"] = context["source_sha256"]
            if upgraded != context:
                raise ValueError(
                    "source migration still requires identical config, split, preprocessing and dataset"
                )
            expected = saved
            migrated_source = saved["source_sha256"]
        engine.load(checkpoint, context=expected)
        resumed_epoch = engine.epoch
    else:
        directory.mkdir(parents=True, exist_ok=False)
    fitted = engine.fit(
        train,
        validation,
        epochs=config.epochs,
        directory=directory,
        context=context,
        patience=config.patience,
    )
    engine.use_best()
    validation_loss, validation_metrics = engine.evaluate(validation(0))
    report = {
        **context,
        "config": config.model_dump(mode="json"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "environment": provenance,
        "started_from_epoch": resumed_epoch,
        "resumed_from_source_sha256": migrated_source,
        "completed_epoch": engine.epoch,
        "global_step": engine.global_step,
        "best_epoch": engine.best_epoch,
        "validation_loss": validation_loss,
        "validation_metrics": validation_metrics,
        "validation_loss_components": engine.evaluation_terms,
        "evaluation_partition": "validation" if selection_only else "test",
        "split_diagnostics": diagnostics,
        "data_quality": dataset_quality,
        "checkpoint": {"best": "best.pt", "last": "last.pt"},
        "probe_requested": probe,
        "elapsed_s": time.perf_counter() - started,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(directory / "training.json", fitted)
    if selection_only:
        write_json(directory / "experiment.json", report)
        return directory, report
    selected_samples = {s.id: s for s in task_samples(samples, config)}
    validation_rows = []
    operating_point = None
    if config.task in {"cascade", "fault_prediction"}:
        validation_rows, _ = export_outputs(
            engine, validation, task, selected_samples, config
        )
        operating_point = (
            choose_threshold(validation_rows)
            if config.task == "cascade"
            else fault_operating_point(validation_rows)
        )
    test_loss, test_metrics = engine.evaluate(test(0))
    report.update(
        test_loss=test_loss,
        test_metrics=test_metrics,
        loss_components=engine.evaluation_terms,
    )
    predictions, physics = export_outputs(
        engine, test, task, selected_samples, config, solver=solver
    )
    if config.task == "fault_prediction":
        report["fault_evaluation"] = fault_prediction_report(
            predictions, operating_point
        )
    if config.task == "cascade":
        training_rows, _ = export_outputs(
            engine, train, task, selected_samples, config, labels_only=True
        )
        report["cascade_evaluation"] = event_report(
            predictions, validation_rows, training_rows, operating_point=operating_point
        )
    if config.task == "criticality":
        report["criticality_ranking"] = criticality_report(
            predictions, selected_samples
        )
    write_json(directory / "predictions.json", predictions)
    if physics:
        write_json(directory / "physics.json", physics)
        report["physics"] = "physics.json"
        report["physical_feasibility"] = physics_summary(physics)
        report["independent_solver_comparison"] = "physics.json" if solver else None
    if probe:
        write_json(
            directory / "probes.json",
            run_probes(model, engine, train, validation, test, directory, config),
        )
        report["probes"] = "probes.json"
    write_json(directory / "experiment.json", report)
    logger.info("saved %s with test loss %.7g", directory, test_loss)
    return directory, report


def compare_runs(
    workspace: Path, version: str, config: ExperimentConfig, models, seeds
) -> Path:
    if (
        not models
        or not seeds
        or len(set(seeds)) != len(seeds)
        or len(set(models)) != len(models)
    ):
        raise ValueError("comparison requires unique models and seeds")
    variants = []
    for label in models:
        model, separator, spatial = label.partition(":")
        if separator and model not in {"temporal", "event_temporal"}:
            raise ValueError(
                "only a temporal model accepts a spatial encoder in compare"
            )
        options = {"temporal_spatial": spatial} if separator else {}
        variants.extend(
            (
                label,
                ExperimentConfig.model_validate(
                    {**config.model_dump(), "model": model, "seed": seed, **options}
                ),
            )
            for seed in seeds
        )
    raw_results = []
    shared_split = None
    for label, variant in variants:
        _, result = run(workspace, version, variant, selection_only=True)
        if shared_split is not None and result["split"] != shared_split:
            raise ValueError("model comparison requires identical partitions")
        shared_split = result["split"]
        raw_results.append(
            {
                "run_id": result["run_id"],
                "model": label,
                "seed": variant.seed,
                "validation_loss": result["validation_loss"],
                "metrics": result["validation_metrics"],
            }
        )
    estimates = {}
    for model in models:
        values = np.array(
            [row["validation_loss"] for row in raw_results if row["model"] == model]
        )
        deviation = float(values.std(ddof=1)) if len(values) > 1 else None
        mean = float(values.mean())
        margin = (
            float(student_t.ppf(0.975, len(values) - 1))
            * deviation
            / math.sqrt(len(values))
            if deviation is not None
            else None
        )
        estimates[model] = {
            "mean": mean,
            "std": deviation,
            "seed_mean_interval_95_t": [mean - margin, mean + margin]
            if margin is not None
            else None,
            "n_seeds": len(values),
        }
    directory = workspace / "comparisons" / uuid4().hex[:12]
    architecture = min(estimates, key=lambda key: (estimates[key]["mean"], key))
    winner = min(
        (row for row in raw_results if row["model"] == architecture),
        key=lambda row: (row["validation_loss"], row["seed"]),
    )
    report = {
        "runs": raw_results,
        "validation_loss": estimates,
        "split_seed": config.split_seed,
        "selection_partition": "validation",
        "selected": winner,
        "test_evaluation": None,
        "uncertainty_basis": "variation across training seeds on the same validation cohort; no test-population interval",
    }
    write_json(directory / "comparison.json", report)
    selected_config = next(
        cfg
        for label, cfg in variants
        if (label, cfg.seed) == (winner["model"], winner["seed"])
    )
    _, final = run(
        workspace, version, selected_config, run_id=winner["run_id"], resume=True
    )
    report["test_evaluation"] = {
        "run_id": final["run_id"],
        "loss": final["test_loss"],
        "metrics": final["test_metrics"],
    }
    write_json(directory / "comparison.json", report)
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["run_id", "model", "seed", "validation_loss"]
        )
        writer.writeheader()
        writer.writerows(
            {key: value for key, value in row.items() if key != "metrics"}
            for row in raw_results
        )
    return directory

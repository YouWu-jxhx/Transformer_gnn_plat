"""Batch inference directly from an experiment checkpoint and an unlabeled dataset."""

from pathlib import Path

import torch

from .data import DatasetStore
from .domain import device_state
from .experiment_data import (
    ExperimentConfig,
    experiment_model,
    model_example,
    normalized_example,
    pack_examples,
)
from .representations import Standardizer
from .tasks import task_for
from .training import CHECKPOINT_FORMAT


@torch.inference_mode()
def infer(workspace: Path, version: str, checkpoint: Path, *, device: str = "cpu"):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format") != CHECKPOINT_FORMAT or "optimizer" in state:
        raise ValueError("inference requires the best.pt selection checkpoint")
    context = state["context"]
    config = ExperimentConfig.model_validate(context["config"])
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but unavailable")
    torch.set_num_threads(config.cpu_threads)
    task = task_for(config.task, config.horizon)
    model = experiment_model(config, task)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    normalizer = Standardizer.from_parameters(context["preprocessing"])
    samples = DatasetStore(workspace).load(version)
    temporal = config.task == "cascade"
    for start in range(0, len(samples), config.batch_size):
        subset = samples[start : start + config.batch_size]
        examples = [
            normalized_example(model_example(sample, config), normalizer, temporal)
            for sample in subset
        ]
        packed = pack_examples(examples, config)
        outputs = model(packed.to(device))
        for field, spec in task.fields.items():
            values = task.probability(field, outputs[field]).cpu()
            offset = 0
            for sample, example in zip(subset, examples, strict=True):
                devices = (
                    sample.case.buses
                    if spec.level == "node"
                    else sample.case.branches
                    if spec.level == "edge"
                    else ()
                )
                states = sample.condition.states
                if temporal:
                    states = (
                        states | sample.trajectory.frames[config.history - 1].states
                    )
                ids = (
                    tuple(item.id for item in devices)
                    if spec.level != "graph"
                    else (sample.id,)
                )
                for i, item in enumerate(ids):
                    eligible = (
                        spec.level == "graph"
                        or device_state(devices[i], states).in_service
                    )
                    if field == "loading":
                        eligible = eligible and devices[i].rate_mva is not None
                    for j, label in enumerate(spec.channels):
                        value = float(values[offset + i, j]) if eligible else None
                        yield {
                            "sample_id": example.order.sample_id,
                            "entity_id": item,
                            "entity_level": spec.level,
                            "field": field,
                            "channel": label,
                            "input_end_s": example.order.input_times[-1]
                            if temporal and config.temporal_axis == "seconds"
                            else None
                            if temporal
                            else (
                                sample.condition.time_s
                                + (config.observation_seconds or 0)
                            ),
                            **(
                                {
                                    "input_end_journal_step": int(
                                        example.order.input_times[-1]
                                    )
                                }
                                if temporal and config.temporal_axis == "journal_step"
                                else {}
                            ),
                            "eligible": eligible,
                            "prediction": value,
                        }
                offset += len(ids)
            if offset != len(values):
                raise ValueError("inference rows do not match graph device IDs")

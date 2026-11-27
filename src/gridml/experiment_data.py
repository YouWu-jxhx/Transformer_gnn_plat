"""Standard experiment config and split-aware model input preparation."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

import torch
import yaml
from pydantic import Field, model_validator

from .contracts import Batch, Target
from .domain import Record
from .models import build_model
from .representations import (
    EDGE_DIM,
    GLOBAL_DIM,
    NODE_DIM,
    OBS_DIM,
    Standardizer,
    batch_graphs,
    batch_histories,
    static_graph,
    temporal_graph,
)
from .splits import SplitEntry, Strategy, make_split
from .tasks import labels_for

TaskName = Literal[
    "power_flow",
    "fault_prediction",
    "fault_identification",
    "susceptibility",
    "criticality",
    "cascade",
]


class ExperimentConfig(Record):
    task: TaskName
    model: Literal["mlp", "graphsage", "transformer", "temporal"]
    strategy: Strategy = "random"
    seed: int = Field(default=19, ge=0, le=2**32 - 1)
    split_seed: int = Field(default=41, ge=0)
    epochs: int = Field(default=12, ge=1)
    hidden: int = Field(default=32, ge=4)
    heads: int = Field(default=4, ge=1)
    batch_size: int = Field(default=8, ge=1)
    learning_rate: float = Field(default=0.005, gt=0)
    history: int = Field(default=2, ge=1)
    horizon: int = Field(default=2, ge=1)
    device: Literal["cpu", "cuda"] = "cpu"
    amp: bool = False
    deterministic: bool = True
    gradient_clip: float | None = Field(default=5.0, gt=0)
    cpu_threads: int = Field(default=1, ge=1)
    patience: int | None = Field(default=None, ge=1)
    group_key: str | None = None
    cutoffs: tuple[float, float] | None = None
    observation_seconds: float | None = Field(default=None, ge=0)
    observation_variable: str = "vm"
    observation_unit: str = "pu"
    observation_sources: tuple[str, ...] = ()
    fault_window_seconds: float | None = Field(default=None, gt=0)
    description: str = ""

    @model_validator(mode="after")
    def check_contract(self):
        if (self.task == "cascade") != (self.model == "temporal"):
            raise ValueError("the standard runner pairs cascade with temporal models")
        if self.model == "transformer" and self.hidden % self.heads:
            raise ValueError("hidden must be divisible by heads")
        if self.amp and self.device != "cuda":
            raise ValueError("amp requires cuda")
        if self.task == "fault_identification" and self.observation_seconds is None:
            raise ValueError("identification requires an explicit measurement cutoff")
        if self.task == "fault_prediction" and self.fault_window_seconds is None:
            raise ValueError("fault prediction requires a declared label window")
        return self


def read_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    )


def _split_entry(sample, config):
    groups = {**sample.groups, "network_case": sample.case.id}
    groups.setdefault("source_group", f"{sample.origin.source}:{sample.origin.raw_id}")
    start = sample.condition.time_s
    end = start
    if sample.trajectory:
        groups["episode"] = sample.trajectory.id
    if config.task == "cascade":
        if (
            not sample.trajectory
            or len(sample.trajectory.frames) < config.history + config.horizon
        ):
            raise ValueError(f"insufficient follow-up for {sample.id}")
        end = sample.trajectory.frames[config.history + config.horizon - 1].time_s
    elif config.task == "fault_identification":
        end += config.observation_seconds
    elif config.task == "fault_prediction":
        end += config.fault_window_seconds
    return SplitEntry(id=sample.id, groups=groups, input_start=start, target_end=end)


def model_example(sample, config):
    if config.task == "cascade":
        return temporal_graph(sample, config.history)
    observed = config.task == "fault_identification"
    return static_graph(
        sample,
        observation=(config.observation_variable, config.observation_unit)
        if observed
        else None,
        cutoff=sample.condition.time_s + config.observation_seconds
        if observed
        else None,
        allowed_sources=frozenset(config.observation_sources)
        if config.observation_sources
        else None,
    )


def normalized_example(graph, standardizer, temporal):
    if temporal:
        return replace(
            graph, frames=tuple(standardizer.transform(frame) for frame in graph.frames)
        )
    return standardizer.transform(graph)


def prepare(samples, config):
    entries = {}
    split = make_split(
        [_split_entry(sample, config) for sample in samples],
        config.strategy,
        config.split_seed,
        group_key=config.group_key,
        cutoffs=config.cutoffs,
    )
    selected = set(split.train + split.validation + split.test)
    temporal = config.task == "cascade"
    for sample in samples:
        if sample.id not in selected:
            continue
        targets = labels_for(
            sample,
            config.task,
            history=config.history,
            horizon=config.horizon,
            fault_window_seconds=config.fault_window_seconds,
        )
        graph = model_example(sample, config)
        if temporal:
            times = tuple(
                frame.time_s
                for frame in sample.trajectory.frames[
                    config.history : config.history + config.horizon
                ]
            )
            graph = replace(graph, order=replace(graph.order, output_times=times))
        if not any(target.mask.any().item() for target in targets.values()):
            raise ValueError(f"sample {sample.id} has no valid labels")
        entries[sample.id] = graph, targets

    standardizer = Standardizer.fit(
        graph
        for key in split.train
        for graph in (entries[key][0].frames if temporal else (entries[key][0],))
    )
    for key, (graph, targets) in entries.items():
        entries[key] = normalized_example(graph, standardizer, temporal), targets

    def batch_source(keys, *, shuffle=False):
        def batches(epoch):
            order = list(keys)
            if shuffle:
                generator = torch.Generator().manual_seed(config.seed + epoch)
                order = [
                    order[i]
                    for i in torch.randperm(len(order), generator=generator).tolist()
                ]
            for i in range(0, len(order), config.batch_size):
                graphs, targets = zip(
                    *(entries[key] for key in order[i : i + config.batch_size]),
                    strict=True,
                )
                model_input = (
                    batch_histories(graphs) if temporal else batch_graphs(graphs)
                )
                yield Batch(
                    model_input,
                    {
                        key: Target(
                            torch.cat([row[key].values for row in targets]),
                            torch.cat([row[key].mask for row in targets]),
                        )
                        for key in targets[0]
                    },
                    tuple(graph.order for graph in graphs),
                )

        return batches

    return (
        split,
        standardizer,
        batch_source(split.train, shuffle=True),
        batch_source(split.validation),
        batch_source(split.test),
    )


def experiment_model(config, task):
    if config.model == "temporal":
        return build_model(
            config.model,
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            hidden=config.hidden,
            horizon=config.horizon,
        )
    dims = NODE_DIM + OBS_DIM if config.task == "fault_identification" else NODE_DIM
    return build_model(
        config.model,
        node_dim=dims,
        edge_dim=EDGE_DIM,
        global_dim=GLOBAL_DIM,
        hidden=config.hidden,
        heads=config.heads,
        fields={
            key: (spec.level, len(spec.channels)) for key, spec in task.fields.items()
        },
    )

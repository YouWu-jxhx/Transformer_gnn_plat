"""Standard experiment config and split-aware model input preparation."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

import torch
import yaml
from pydantic import Field, model_validator

from .contracts import Batch, EntityOrder, Target
from .dataset_audit import topology_key
from .domain import Record
from .interpretability import ProbeSettings
from .models import build_model
from .physics_loss import PhysicsLossConfig, ac_case_input
from .representations import (
    EDGE_DIM,
    GLOBAL_DIM,
    NODE_DIM,
    OBS_DIM,
    Graph,
    Standardizer,
    batch_graphs,
    batch_histories,
    heterogeneous_graph,
    static_graph,
    temporal_graph,
)
from .splits import SplitEntry, Strategy, describe_split, make_split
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
    model: Literal[
        "mlp",
        "graphsage",
        "transformer",
        "temporal",
        "edge_gnn",
        "event_temporal",
        "hetero",
    ]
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
    temporal_axis: Literal["seconds", "journal_step"] = "seconds"
    quality_policy: Literal["error", "exclude"] = "error"
    require_recorded_states: bool = False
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
    physics: PhysicsLossConfig | None = None
    probes: ProbeSettings | None = None
    description: str = ""

    @model_validator(mode="after")
    def check_contract(self):
        if (self.task == "cascade") != (self.model in {"temporal", "event_temporal"}):
            raise ValueError("the standard runner pairs cascade with temporal models")
        if self.temporal_axis == "journal_step" and (
            self.task != "cascade" or self.strategy == "temporal"
        ):
            raise ValueError(
                "journal positions support cascade windows but not chronological splits"
            )
        if self.physics is not None and self.task != "power_flow":
            raise ValueError("the AC physics objective requires the power_flow task")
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
    groups = {
        **sample.groups,
        "network_case": sample.case.id,
        "network_size": str(len(sample.case.buses)),
        "topology": topology_key(sample),
    }
    if sample.initial_fault:
        groups["initial_fault"] = sample.initial_fault.id
    groups.setdefault("operating_condition", sample.condition.id)
    groups.setdefault("source_group", f"{sample.origin.source}:{sample.origin.raw_id}")
    start = sample.condition.time_s
    cutoff = end = start
    if sample.trajectory:
        groups["episode"] = sample.trajectory.id
    if config.task == "cascade":
        if (
            not sample.trajectory
            or len(sample.trajectory.frames) < config.history + config.horizon
        ):
            raise ValueError(f"insufficient follow-up for {sample.id}")
        start = sample.trajectory.frames[0].time_s
        cutoff = sample.trajectory.frames[config.history - 1].time_s
        end = sample.trajectory.frames[config.history + config.horizon - 1].time_s
    elif config.task == "fault_identification":
        end += config.observation_seconds
        cutoff = end
    elif config.task == "fault_prediction":
        end += config.fault_window_seconds
    return SplitEntry(
        id=sample.id, groups=groups, input_start=start, input_end=cutoff, target_end=end
    )


def model_example(sample, config):
    if config.task == "cascade":
        if (
            sample.trajectory is None
            or sample.trajectory.time_axis != config.temporal_axis
        ):
            raise ValueError(
                "cascade trajectory time axis does not match the experiment configuration"
            )
        return temporal_graph(sample, config.history)
    observed = config.task == "fault_identification"
    options = dict(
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
    if config.model == "hetero":
        data, ids = heterogeneous_graph(sample, **options)
        return Graph(data, EntityOrder(sample.id, ids["bus"], ids["physical_branch"]))
    return static_graph(sample, **options)


def normalized_example(graph, standardizer, temporal):
    if temporal:
        return replace(
            graph, frames=tuple(standardizer.transform(frame) for frame in graph.frames)
        )
    return standardizer.transform(graph)


def _quality_rejection(sample, config):
    if config.task == "power_flow":
        if sample.snapshot is not None and sample.snapshot.converged is False:
            return "exclude known nonconverged power-flow samples"
        if config.physics is None or config.physics.supervised:
            if sample.snapshot is None or sample.snapshot.converged is not True:
                return "AC PF labels require a converged reference snapshot"
    if config.task != "cascade":
        return None
    trajectory = sample.trajectory
    if trajectory is None or len(trajectory.frames) < config.history:
        return "insufficient history"
    if trajectory.time_axis != config.temporal_axis:
        return "trajectory time axis differs from the experiment"
    if len(trajectory.frames) < config.history + config.horizon:
        return "insufficient follow-up"
    if sample.simulation:
        flags = set(sample.simulation.quality_flags)
        if flags & {
            "missing_event_journal",
            "missing_after_initial",
            "incomplete_simulation",
        }:
            return "incomplete simulator event history"
        if config.require_recorded_states and not sample.simulation.states_recorded:
            return "simulator physical snapshots were not recorded"
    return None


def prepare(samples, config, *, diagnostics=None):
    entries = {}
    rejected = {
        sample.id: reason
        for sample in samples
        if (reason := _quality_rejection(sample, config)) is not None
    }
    if rejected and config.quality_policy == "error":
        key, reason = next(iter(rejected.items()))
        raise ValueError(f"{key}: {reason}")
    split_entries = [
        _split_entry(sample, config) for sample in samples if sample.id not in rejected
    ]
    split = make_split(
        split_entries,
        config.strategy,
        config.split_seed,
        group_key=config.group_key,
        cutoffs=config.cutoffs,
    )
    if diagnostics is not None:
        diagnostics.update(
            describe_split(
                split_entries, split, config.group_key, axis=config.temporal_axis
            )
        )
        diagnostics["quality_exclusions"] = rejected
    selected = set(split.train + split.validation + split.test)
    temporal = config.task == "cascade"
    physics_enabled = config.physics is not None and any(
        config.physics.weights.values()
    )
    unlabeled_allowed = physics_enabled and config.physics.supervised == 0
    ac_inputs = {
        s.id: ac_case_input(s) for s in samples if physics_enabled and s.id in selected
    }
    for sample in samples:
        if sample.id not in selected:
            continue
        targets = labels_for(
            sample,
            config.task,
            history=config.history,
            horizon=config.horizon,
            fault_window_seconds=config.fault_window_seconds,
            allow_unlabeled=unlabeled_allowed,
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
        if not unlabeled_allowed and not any(
            target.mask.any().item() for target in targets.values()
        ):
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
                model_input = pack_examples(graphs, config)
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
                    tuple(ac_inputs[key] for key in order[i : i + config.batch_size])
                    if physics_enabled
                    else None,
                )

        return batches

    return (
        split,
        standardizer,
        batch_source(split.train, shuffle=True),
        batch_source(split.validation),
        batch_source(split.test),
    )


def pack_examples(graphs, config):
    if config.task == "cascade":
        return batch_histories(graphs, include_events=config.model == "event_temporal")
    return batch_graphs(graphs)


def experiment_model(config, task):
    if config.model in {"temporal", "event_temporal"}:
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

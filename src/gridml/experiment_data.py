"""Standard experiment config and split-aware model input preparation."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

import torch
import yaml
from pydantic import Field, model_validator

from .contracts import Batch, EntityOrder, Target
from .coverage import window_has_coverage
from .dataset_audit import topology_key
from .domain import Record
from .interpretability import ProbeSettings
from .models import build_model
from .physics_loss import PhysicsLossConfig, ac_case_input
from .representations import (
    DYNAMIC_EDGE,
    DYNAMIC_NODE,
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
from .task_inputs import (
    event_quality,
    fault_input_view,
    power_flow_eligibility,
    power_flow_view,
)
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
    window_stride: int = Field(default=0, ge=0)
    partial_targets: bool = False
    allow_unverified_events: bool = False
    temporal_features: Literal["legacy", "dynamic"] = "dynamic"
    minimum_window_coverage: float = Field(default=0, ge=0, le=1)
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
    fault_window_steps: int | None = Field(default=None, gt=0, strict=True)
    physics: PhysicsLossConfig | None = None
    probes: ProbeSettings | None = None
    description: str = ""

    @model_validator(mode="after")
    def check_contract(self):
        if (self.task == "cascade") != (self.model in {"temporal", "event_temporal"}):
            raise ValueError("the standard runner pairs cascade with temporal models")
        if self.temporal_axis == "journal_step" and (
            self.task not in {"cascade", "fault_prediction"}
            or self.strategy == "temporal"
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
        if self.task == "fault_prediction":
            expected = (
                self.fault_window_steps
                if self.temporal_axis == "journal_step"
                else self.fault_window_seconds
            )
            other = (
                self.fault_window_seconds
                if self.temporal_axis == "journal_step"
                else self.fault_window_steps
            )
            if expected is None or other is not None:
                raise ValueError(
                    "fault prediction requires exactly one matching label window"
                )
        elif self.fault_window_steps is not None:
            raise ValueError("fault_window_steps only applies to fault prediction")
        return self


def checkpoint_config(values) -> ExperimentConfig:
    defaults = (
        {"temporal_features": "legacy"} if values.get("task") == "cascade" else {}
    )
    return ExperimentConfig.model_validate({**defaults, **values})


def read_config(path: Path) -> ExperimentConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise ValueError(f"invalid experiment YAML {path}: {error}") from error
    return ExperimentConfig.model_validate(raw)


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
        if not sample.trajectory or len(sample.trajectory.frames) < config.history + (
            1 if config.partial_targets else config.horizon
        ):
            raise ValueError(f"insufficient follow-up for {sample.id}")
        start = sample.trajectory.frames[0].time_s
        cutoff = sample.trajectory.frames[config.history - 1].time_s
        last = len(sample.trajectory.frames) - 1
        end = sample.trajectory.frames[
            last
            if config.window_stride
            else min(last, config.history + config.horizon - 1)
        ].time_s
    elif config.task == "fault_identification":
        end += config.observation_seconds
        cutoff = end
    elif config.task == "fault_prediction":
        end += config.fault_window_steps or config.fault_window_seconds
    return SplitEntry(
        id=sample.id, groups=groups, input_start=start, input_end=cutoff, target_end=end
    )


def window_starts(sample, config, *, inference=False):
    if config.task != "cascade":
        return (0,)
    trajectory = sample.trajectory
    followup = 0 if inference else 1 if config.partial_targets else config.horizon
    last = len(trajectory.frames) - config.history - followup if trajectory else -1
    return range(0, last + 1, config.window_stride or (last + 1)) if last >= 0 else ()


def model_example(sample, config, *, window_start=0, frame_cache=None):
    if config.task == "cascade":
        if (
            sample.trajectory is None
            or sample.trajectory.time_axis != config.temporal_axis
        ):
            raise ValueError(
                "cascade trajectory time axis does not match the experiment configuration"
            )
        return temporal_graph(
            sample,
            config.history,
            start=window_start,
            dynamic=config.temporal_features == "dynamic",
            cache=frame_cache,
        )
    if config.task == "fault_prediction":
        sample = fault_input_view(sample)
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
        eligibility, reason = power_flow_eligibility(sample)
        if eligibility == "unsuitable":
            return reason
        if eligibility == "physics_only" and (
            config.physics is None or config.physics.supervised
        ):
            return "AC PF labels require a converged reference snapshot: " + reason
    if config.task in {"cascade", "fault_prediction"}:
        issues = event_quality(sample)
        if issues and not config.allow_unverified_events:
            return ", ".join(issues)
    if (
        config.task == "fault_identification"
        and sample.trajectory
        and sample.trajectory.time_axis != "seconds"
    ):
        return "fault identification requires physical measurement time"
    if config.task == "fault_identification" and not any(
        m.quality == "valid"
        and (m.variable, m.unit)
        == (config.observation_variable, config.observation_unit)
        and m.time_s <= sample.condition.time_s + config.observation_seconds
        and (not config.observation_sources or m.source in config.observation_sources)
        for m in sample.measurements.records
    ):
        return "no independent observed measurements at the cutoff"
    if config.task != "cascade":
        return None
    trajectory = sample.trajectory
    if trajectory is None or len(trajectory.frames) < config.history:
        return "insufficient history"
    if trajectory.time_axis != config.temporal_axis:
        return "trajectory time axis differs from the experiment"
    if len(trajectory.frames) < config.history + (
        1 if config.partial_targets else config.horizon
    ):
        return "insufficient follow-up"
    if sample.simulation:
        if config.require_recorded_states and not sample.simulation.states_recorded:
            return "simulator physical snapshots were not recorded"
    return None


def prepare(samples, config, *, diagnostics=None):
    entries = {}
    if config.task == "power_flow":
        samples = tuple(power_flow_view(sample) for sample in samples)
    rejected = {
        sample.id: reason
        for sample in samples
        if (reason := _quality_rejection(sample, config)) is not None
    }
    if config.task not in {"power_flow", "cascade"}:
        for sample in samples:
            if sample.id not in rejected:
                try:
                    target = labels_for(
                        sample,
                        config.task,
                        fault_window_seconds=config.fault_window_seconds,
                        fault_window_steps=config.fault_window_steps,
                        allow_unverified_events=config.allow_unverified_events,
                    )
                    if not any(t.mask.any().item() for t in target.values()):
                        rejected[sample.id] = "no valid target labels"
                except ValueError as error:
                    rejected[sample.id] = str(error)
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
    dropped_windows = {}
    window_counts = {}
    for sample in samples:
        if sample.id not in selected:
            continue
        frame_cache = {}
        window_counts[sample.id] = 0
        for start in window_starts(sample, config):
            targets = labels_for(
                sample,
                config.task,
                history=config.history,
                horizon=config.horizon,
                fault_window_seconds=config.fault_window_seconds,
                fault_window_steps=config.fault_window_steps,
                allow_unlabeled=unlabeled_allowed,
                window_start=start,
                partial=config.partial_targets,
                allow_unverified_events=config.allow_unverified_events,
            )
            key = (sample.id, start)
            if not unlabeled_allowed and not any(
                t.mask.any().item() for t in targets.values()
            ):
                dropped_windows[f"{sample.id}@{start}"] = "no valid labels"
                continue
            if (
                temporal
                and config.minimum_window_coverage
                and not window_has_coverage(
                    sample, start, config.history, config.minimum_window_coverage
                )
            ):
                dropped_windows[f"{sample.id}@{start}"] = (
                    "insufficient history coverage"
                )
                continue
            graph = model_example(
                sample, config, window_start=start, frame_cache=frame_cache
            )
            if temporal:
                stop = start + config.history
                coords = tuple(
                    frame.time_s
                    for frame in sample.trajectory.frames[stop : stop + config.horizon]
                )
                graph = replace(
                    graph,
                    order=replace(
                        graph.order,
                        output_times=coords + (None,) * (config.horizon - len(coords)),
                    ),
                )
            entries[key] = graph, targets
            window_counts[sample.id] += 1
    key_by_sample = {}
    for pair in entries:
        key_by_sample.setdefault(pair[0], []).append(pair)
    partitions = {
        part: [
            pair for key in getattr(split, part) for pair in key_by_sample.get(key, [])
        ]
        for part in ("train", "validation", "test")
    }
    if not all(partitions.values()):
        raise ValueError(
            f"at least one partition has no eligible windows: { {k: len(v) for k, v in partitions.items()} }"
        )
    if diagnostics is not None:
        diagnostics["window_counts"] = {
            part: len(keys) for part, keys in partitions.items()
        }
        diagnostics["windows_by_sample"] = window_counts
        diagnostics["excluded_windows"] = dropped_windows

    training_graphs = {}
    for pair in partitions["train"]:
        graph = entries[pair][0]
        if temporal:
            for frame, coordinate in zip(
                graph.frames, graph.order.input_times, strict=True
            ):
                training_graphs[(pair[0], coordinate)] = frame
        else:
            training_graphs[pair] = graph
    standardizer = Standardizer.fit(training_graphs.values())
    transformed_frames = {}
    for key, (graph, targets) in entries.items():
        if temporal:
            normalized = []
            for frame, coordinate in zip(
                graph.frames, graph.order.input_times, strict=True
            ):
                frame_key = (key[0], coordinate)
                if frame_key not in transformed_frames:
                    transformed_frames[frame_key] = standardizer.transform(frame)
                normalized.append(transformed_frames[frame_key])
            graph = replace(graph, frames=tuple(normalized))
        else:
            graph = standardizer.transform(graph)
        entries[key] = graph, targets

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
                    tuple(ac_inputs[key[0]] for key in order[i : i + config.batch_size])
                    if physics_enabled
                    else None,
                )

        return batches

    return (
        split,
        standardizer,
        batch_source(partitions["train"], shuffle=True),
        batch_source(partitions["validation"]),
        batch_source(partitions["test"]),
    )


def pack_examples(graphs, config):
    if config.task == "cascade":
        return batch_histories(graphs, include_events=config.model == "event_temporal")
    return batch_graphs(graphs)


def experiment_model(config, task):
    if config.model in {"temporal", "event_temporal"}:
        return build_model(
            config.model,
            node_dim=NODE_DIM
            + (2 * DYNAMIC_NODE if config.temporal_features == "dynamic" else 0),
            edge_dim=EDGE_DIM
            + (2 * DYNAMIC_EDGE if config.temporal_features == "dynamic" else 0),
            hidden=config.hidden,
            horizon=config.horizon,
            **(
                {"extended": config.temporal_features == "dynamic"}
                if config.model == "event_temporal"
                else {}
            ),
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

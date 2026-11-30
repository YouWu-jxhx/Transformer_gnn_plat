"""Standard experiment config and split-aware model input preparation."""

import math
from dataclasses import replace
from pathlib import Path
from typing import Literal

import torch
import yaml
from pydantic import Field, model_validator

from .contracts import Batch, EntityOrder, Target
from .coverage import COVERAGE_FIELDS, window_has_coverage
from .dataset_audit import topology_key
from .domain import Record, device_state
from .interpretability import ProbeSettings
from .models import build_model
from .observations import (
    OBSERVATION_WIDTH,
    MeasurementSlot,
    ObservationChannel,
    latest_measurements,
    observation_coverage,
)
from .pf_stages import pf_fingerprint, power_flow_stages
from .physics_loss import PhysicsLossConfig, ac_case_input
from .representations import (
    DYNAMIC_EDGE,
    DYNAMIC_NODE,
    EDGE_DIM,
    GLOBAL_DIM,
    HETERO_FEATURES,
    NODE_DIM,
    OBS_DIM,
    PHYSICAL_EDGE_DIM,
    PHYSICAL_NODE_DIM,
    POST_NODE_DIM,
    Graph,
    Standardizer,
    batch_graphs,
    batch_histories,
    heterogeneous_graph,
    static_graph,
    temporal_graph,
)
from .risk import BranchExposure, coordinate_end
from .splits import SplitEntry, Strategy, describe_split, make_split
from .task_inputs import (
    event_quality,
    fault_input_frame,
    fault_input_view,
    has_controlled_protocol,
    pf_exogenous_input,
    power_flow_eligibility,
    power_flow_view,
)
from .tasks import PFObjective, labels_for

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
    pos_weight: float = Field(default=1, gt=0)
    focal_gamma: float = Field(default=0, ge=0)
    allow_unverified_events: bool = False
    temporal_features: Literal["legacy", "dynamic"] = "dynamic"
    minimum_window_coverage: float = Field(default=0, ge=0, le=1)
    feature_coverage: dict[str, float] = Field(default_factory=dict)
    temporal_spatial: Literal["graphsage", "edge_gnn", "transformer"] = "graphsage"
    temporal_branch_ratings: bool = False
    min_event_class_groups: int = Field(default=0, ge=0)
    criticality_context_features: bool = False
    event_device_features: bool = False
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
    observation_channels: tuple[ObservationChannel, ...] = ()
    fault_context: Literal["as_recorded", "pre_contingency", "post_contingency"] = (
        "as_recorded"
    )
    fault_post_input: Literal["topology", "solved"] = "topology"
    fault_window_seconds: float | None = Field(default=None, gt=0)
    fault_window_steps: int | None = Field(default=None, gt=0, strict=True)
    pf_mode: Literal["legacy", "stages"] = "legacy"
    physical_features: bool = False
    pf_objective: PFObjective | None = None
    physics: PhysicsLossConfig | None = None
    probes: ProbeSettings | None = None
    description: str = ""

    @model_validator(mode="after")
    def check_contract(self):
        if (self.task == "cascade") != (self.model in {"temporal", "event_temporal"}):
            raise ValueError("the standard runner pairs cascade with temporal models")
        if any(
            key not in COVERAGE_FIELDS or not 0 <= value <= 1
            for key, value in self.feature_coverage.items()
        ):
            raise ValueError("invalid feature_coverage threshold")
        if (
            self.feature_coverage
            or self.temporal_spatial != "graphsage"
            or self.temporal_branch_ratings
        ) and self.task != "cascade":
            raise ValueError("temporal coverage and encoders require cascade")
        if self.min_event_class_groups and self.task not in {
            "cascade",
            "fault_prediction",
        }:
            raise ValueError(
                "event support thresholds require an event forecasting task"
            )
        if self.criticality_context_features and (
            self.task != "criticality" or self.model == "hetero"
        ):
            raise ValueError(
                "criticality context requires a homogeneous criticality model"
            )
        if self.event_device_features and self.model != "event_temporal":
            raise ValueError("event device features require event_temporal")
        if self.temporal_axis == "journal_step" and (
            self.task not in {"cascade", "fault_prediction"}
            or self.strategy == "temporal"
        ):
            raise ValueError(
                "journal positions support cascade windows but not chronological splits"
            )
        if self.pf_mode == "stages" and (
            self.task != "power_flow" or self.strategy == "temporal"
        ):
            raise ValueError(
                "stage PF requires a grouped physical split rather than journal chronology"
            )
        if self.pf_objective is not None and (
            self.task != "power_flow"
            or not self.physical_features
            or (self.pf_objective.generators and self.model != "hetero")
        ):
            raise ValueError(
                "PF objective needs physical features; generator outputs require hetero"
            )
        if self.physical_features and self.task == "cascade":
            raise ValueError(
                "static physical feature layout is separate from cascade temporal features"
            )
        if self.physics is not None and self.task != "power_flow":
            raise ValueError("the AC physics objective requires the power_flow task")
        if (
            self.model == "transformer" or self.temporal_spatial == "transformer"
        ) and self.hidden % self.heads:
            raise ValueError("hidden must be divisible by heads")
        if self.amp and self.device != "cuda":
            raise ValueError("amp requires cuda")
        if (self.pos_weight != 1 or self.focal_gamma != 0) and self.task not in {
            "cascade",
            "fault_prediction",
            "fault_identification",
        }:
            raise ValueError(
                "positive weighting and focal loss require binary event labels"
            )
        if self.observation_channels:
            if self.task != "fault_identification":
                raise ValueError("observation channels require fault identification")
            keys = {
                (c.level, c.variable, c.unit, c.source, c.lookback_s)
                for c in self.observation_channels
            }
            if len(keys) != len(self.observation_channels):
                raise ValueError("duplicate measurement channel")
            if self.observation_sources and any(
                c.source not in self.observation_sources
                for c in self.observation_channels
            ):
                raise ValueError(
                    "measurement channel source is excluded by observation_sources"
                )
        if self.task == "fault_identification" and self.observation_seconds is None:
            raise ValueError("identification requires an explicit measurement cutoff")
        if self.fault_post_input == "solved" and (
            self.task != "fault_prediction" or self.fault_context != "post_contingency"
        ):
            raise ValueError(
                "solved fault input requires post_contingency fault prediction"
            )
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
        elif self.fault_window_steps is not None or self.fault_context != "as_recorded":
            raise ValueError(
                "fault windows and contingency context require fault prediction"
            )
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
        "installed_structure": topology_key(sample, installed=True),
    }
    if sample.initial_fault:
        groups["initial_fault"] = sample.initial_fault.id
    groups.setdefault("operating_condition", sample.condition.id)
    groups.setdefault("source_group", f"{sample.origin.source}:{sample.origin.raw_id}")
    groups["operating_input"] = pf_fingerprint(
        sample.case, pf_exogenous_input(sample).condition
    )
    if config.task == "power_flow" and "pf_input" not in groups:
        groups["pf_input"] = groups["operating_input"]
    start = (
        fault_input_view(
            sample, config.fault_context, post_input=config.fault_post_input
        ).condition.time_s
        if config.task == "fault_prediction"
        else sample.condition.time_s
    )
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
        end = coordinate_end(
            start,
            config.fault_window_steps or config.fault_window_seconds,
            config.temporal_axis,
        )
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


def model_example(
    sample, config, *, window_start=0, frame_cache=None, legacy_post_controls=False
):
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
            ratings=config.temporal_branch_ratings,
            cache=frame_cache,
        )
    solved = config.task == "fault_prediction" and config.fault_post_input == "solved"
    frame = (
        fault_input_frame(
            sample,
            config.fault_context,
            post_input="solved",
            legacy_post_controls=legacy_post_controls,
        )
        if solved
        else None
    )
    if config.task == "fault_prediction":
        sample = fault_input_view(
            sample,
            config.fault_context,
            post_input=config.fault_post_input,
            legacy_post_controls=legacy_post_controls,
        )
    observed = config.task == "fault_identification"
    options = dict(
        physical=config.physical_features or solved,
        frame=frame,
        solved_input=solved,
        legacy_post_controls=legacy_post_controls,
        observation=(config.observation_variable, config.observation_unit)
        if observed and not config.observation_channels
        else None,
        observation_channels=config.observation_channels,
        cutoff=sample.condition.time_s + config.observation_seconds
        if observed
        else None,
        allowed_sources=frozenset(config.observation_sources)
        if config.observation_sources
        else None,
    )
    if config.model == "hetero":
        data, ids = heterogeneous_graph(sample, **options)
        return Graph(
            data,
            EntityOrder(
                sample.id,
                ids["bus"],
                ids["physical_branch"],
                generator_ids=ids["generator"],
            ),
        )
    if config.criticality_context_features:
        context = sample.criticality_context
        if context is None:
            raise ValueError(
                "criticality context requires an observed pre-intervention state"
            )
        options["frame"] = context.frame
        graph = static_graph(sample, **options)
        _add_criticality_features(graph, sample, context)
        return graph
    return static_graph(sample, **options)


def _add_criticality_features(graph, sample, context):
    frame = context.frame
    initial = set(context.initial_devices)
    scope = set(frame.observed_devices or ())
    states = sample.condition.states | frame.states
    affected_buses = {
        d.bus
        for d in (*sample.case.generators, *sample.case.loads, *sample.case.shunts)
        if d.id in initial
    }
    nodes = []
    for bus in sample.case.buses:
        point = (
            frame.buses.get(bus.id)
            if bus.id in scope and device_state(bus, states).in_service
            else None
        )
        p, q = (point.p_mw, point.q_mvar) if point else (None, None)
        nodes.append(
            (
                (p or 0) / sample.case.base_mva,
                (q or 0) / sample.case.base_mva,
                p is not None,
                q is not None,
                bus.id in initial,
                bus.id in affected_buses,
            )
        )
    edges = [
        (
            branch.id in initial,
            math.log1p(context.intervention_offset),
            context.axis == "journal_step",
        )
        for branch in sample.case.branches
    ]
    data = graph.data
    data.x = torch.cat((data.x, torch.tensor(nodes, dtype=torch.float32)), dim=1)
    data.branch_attr = torch.cat(
        (data.branch_attr, torch.tensor(edges, dtype=torch.float32).reshape(-1, 3)),
        dim=1,
    )


def normalized_example(graph, standardizer, temporal):
    if temporal:
        return replace(
            graph, frames=tuple(standardizer.transform(frame) for frame in graph.frames)
        )
    return standardizer.transform(graph)


def _quality_rejection(sample, config):
    if config.criticality_context_features and sample.criticality_context is None:
        return "missing observed pre-intervention context"
    if config.task == "power_flow":
        eligibility, reason = power_flow_eligibility(sample)
        if eligibility == "unsuitable":
            return reason
        if eligibility == "physics_only" and (
            config.physics is None or config.physics.supervised
        ):
            return "AC PF labels require a converged reference snapshot: " + reason
    if config.task in {"cascade", "fault_prediction"}:
        if has_controlled_protocol(sample):
            return "controlled trials require a separate consequence protocol"
        issues = event_quality(sample)
        if issues and not config.allow_unverified_events:
            return ", ".join(issues)
    if (
        config.task == "fault_identification"
        and sample.trajectory
        and sample.trajectory.time_axis != "seconds"
    ):
        return "fault identification requires physical measurement time"
    if config.task == "fault_identification" and config.observation_channels:
        report = observation_coverage(
            sample,
            config.observation_channels,
            sample.condition.time_s + config.observation_seconds,
        )
        if not any(row["valid"] for row in report):
            return "no fresh valid observations in configured channels"
        if not all(row["meets_minimum"] for row in report):
            return "configured sensor channel does not meet minimum coverage"
    if config.task == "fault_identification" and not config.observation_channels:
        rows = latest_measurements(
            sample,
            (config.observation_variable, config.observation_unit),
            sample.condition.time_s + config.observation_seconds,
            frozenset(config.observation_sources)
            if config.observation_sources
            else None,
        )
        inventory = (
            sample.case.devices if config.model == "hetero" else sample.case.buses
        )
        if not any(d.id in rows and rows[d.id].quality == "valid" for d in inventory):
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


def task_samples(
    samples,
    config,
    *,
    inference=False,
    legacy_pf_inputs=False,
    legacy_slack=False,
    pf_exclusions=None,
):
    if config.task != "power_flow":
        return tuple(samples)
    if config.pf_mode == "legacy":
        rows = (
            power_flow_view(
                s,
                use_reference=not inference,
                exclusions=pf_exclusions,
                legacy_controls=legacy_pf_inputs or legacy_slack,
            )
            for s in samples
        )
    else:
        rows = (
            view
            for sample in samples
            for view in power_flow_stages(
                sample,
                inference=inference,
                legacy_inputs=legacy_pf_inputs,
                legacy_slack=legacy_slack,
                exclusions=pf_exclusions,
                physics_only=config.physics is not None
                and not config.physics.supervised,
            )
        )
    return tuple(
        s if legacy_pf_inputs else pf_exogenous_input(s, legacy_slack=legacy_slack)
        for s in rows
    )


def prepare(samples, config, *, diagnostics=None):
    entries = {}
    input_ids = {s.id for s in samples}
    pf_exclusions = {}
    samples = task_samples(samples, config, pf_exclusions=pf_exclusions)
    if diagnostics is not None and config.task == "power_flow":
        diagnostics["pf_stage_exclusions"] = pf_exclusions
    represented = {s.id for s in samples} | {
        s.power_flow_origin.sample_id for s in samples if s.power_flow_origin
    }
    absent = {
        key: "no admissible matched PF stages"
        for key in sorted(input_ids - represented)
    }
    if not samples:
        raise ValueError("no admissible task samples")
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
                        fault_context=config.fault_context,
                        fault_post_input=config.fault_post_input,
                        allow_unverified_events=config.allow_unverified_events,
                    )
                    if not any(t.mask.any().item() for t in target.values()):
                        rejected[sample.id] = "no valid target labels"
                except ValueError as error:
                    rejected[sample.id] = str(error)
    rejected.update(absent)
    if rejected and config.quality_policy == "error":
        key, reason = next(iter(rejected.items()))
        raise ValueError(f"{key}: {reason}")
    split_entries = [
        _split_entry(sample, config) for sample in samples if sample.id not in rejected
    ]
    independent = ("episode", "source_group")
    fixed_fault_split = config.task == "cascade" and config.strategy == "initial_fault"
    if not fixed_fault_split:
        independent += ("operating_input",)
    if config.task == "power_flow":
        independent += ("pf_input",)
        if config.pf_mode == "stages" or any(s.simulation for s in samples):
            independent += ("operating_condition",)
    split = make_split(
        split_entries,
        config.strategy,
        config.split_seed,
        group_key=config.group_key,
        cutoffs=config.cutoffs,
        independent=independent,
        coalesce=config.strategy != "temporal",
    )
    if diagnostics is not None:
        diagnostics.update(
            describe_split(
                split_entries,
                split,
                config.group_key,
                axis=next(
                    (s.power_flow_origin.axis for s in samples if s.power_flow_origin),
                    config.temporal_axis,
                )
                if config.pf_mode == "stages"
                else config.temporal_axis,
            )
        )
        diagnostics["quality_exclusions"] = rejected
        diagnostics["operating_condition_scope"] = (
            "shared_condition_allowed_for_initial_fault_holdout"
            if fixed_fault_split
            else "disjoint_identical_physical_inputs"
        )
        if config.observation_channels:
            diagnostics["measurement_coverage"] = {
                s.id: observation_coverage(
                    s,
                    config.observation_channels,
                    s.condition.time_s + config.observation_seconds,
                )
                for s in samples
            }
    selected = set(split.train + split.validation + split.test)
    temporal = config.task == "cascade"
    physics_enabled = config.physics is not None and any(
        config.physics.weights.values()
    )
    unlabeled_allowed = physics_enabled and config.physics.supervised == 0
    ac_inputs = {
        s.id: ac_case_input(s, safety_terms=config.physics.weights)
        for s in samples
        if physics_enabled and s.id in selected
    }
    dropped_windows = {}
    window_counts = {}
    for sample in samples:
        if sample.id not in selected:
            continue
        frame_cache = {}
        risk = BranchExposure(sample) if temporal else None
        window_counts[sample.id] = 0
        for start in window_starts(sample, config):
            targets = labels_for(
                sample,
                config.task,
                history=config.history,
                horizon=config.horizon,
                fault_window_seconds=config.fault_window_seconds,
                fault_window_steps=config.fault_window_steps,
                fault_context=config.fault_context,
                fault_post_input=config.fault_post_input,
                allow_unlabeled=unlabeled_allowed,
                window_start=start,
                partial=config.partial_targets,
                allow_unverified_events=config.allow_unverified_events,
                generator_targets=bool(
                    config.pf_objective and config.pf_objective.generators
                ),
                derive_loading=True,
                risk=risk,
            )
            key = (sample.id, start)
            if not unlabeled_allowed and not any(
                t.mask.any().item() for t in targets.values()
            ):
                dropped_windows[f"{sample.id}@{start}"] = "no valid labels"
                continue
            if (
                temporal
                and (config.minimum_window_coverage or config.feature_coverage)
                and not window_has_coverage(
                    sample,
                    start,
                    config.history,
                    config.minimum_window_coverage,
                    config.feature_coverage,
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

    if config.task in {"cascade", "fault_prediction"}:
        field = "events" if temporal else "fault_prediction"
        by_id = {entry.id: entry for entry in split_entries}
        support = {}
        for part, keys in partitions.items():
            positives, negatives = set(), set()
            for key in keys:
                target = entries[key][1][field]
                values = target.values[target.mask]
                entry = by_id[key[0]]
                group = entry.groups["source_group"]
                if (values == 1).any():
                    positives.add(group)
                if (values == 0).any():
                    negatives.add(group)
            support[part] = {
                "positive_scenarios": len(positives),
                "negative_scenarios": len(negatives),
            }
        if diagnostics is not None:
            diagnostics["event_support_by_partition"] = support
        if any(
            min(counts.values()) < config.min_event_class_groups
            for counts in support.values()
        ):
            raise ValueError(
                f"insufficient verified event support for each class and partition: {support}"
            )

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
    standardizer = Standardizer.fit(
        training_graphs.values(), measurement_slots=measurement_slots(config)
    )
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
                            torch.cat([row[key].weight for row in targets])
                            if targets[0][key].weight is not None
                            else None,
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


def measurement_slots(config):
    if config.task != "fault_identification":
        return ()
    hetero = config.model == "hetero"
    nodes = ("bus",) if hetero else ("x",)
    branches = ("branch", "transformer") if hetero else ("branch_attr",)
    node_offset = NODE_DIM + (PHYSICAL_NODE_DIM if config.physical_features else 0)
    branch_offset = EDGE_DIM + (PHYSICAL_EDGE_DIM if config.physical_features else 0)
    if not config.observation_channels:
        layouts = [(nodes, NODE_DIM)]
        if hetero:
            layouts.extend(
                [
                    (branches, branch_offset),
                    (
                        ("generator",),
                        HETERO_FEATURES["generator"]
                        + (2 if config.physical_features else 0),
                    ),
                    (("load", "shunt"), HETERO_FEATURES["load"]),
                ]
            )
        return tuple(
            MeasurementSlot(
                tensors=names,
                offset=offset,
                width=OBS_DIM,
                unit=config.observation_unit,
            )
            for names, offset in layouts
        )
    positions = {"bus": [nodes, node_offset], "branch": [branches, branch_offset]}
    slots = []
    for channel in config.observation_channels:
        names, offset = positions[channel.level]
        slots.append(
            MeasurementSlot(
                tensors=names, offset=offset, width=OBSERVATION_WIDTH, unit=channel.unit
            )
        )
        positions[channel.level][1] += OBSERVATION_WIDTH
    return tuple(slots)


def experiment_model(config, task):
    if config.model in {"temporal", "event_temporal"}:
        return build_model(
            config.model,
            node_dim=NODE_DIM
            + (2 * DYNAMIC_NODE if config.temporal_features == "dynamic" else 0),
            edge_dim=EDGE_DIM
            + (2 * DYNAMIC_EDGE if config.temporal_features == "dynamic" else 0)
            + (2 if config.temporal_branch_ratings else 0),
            hidden=config.hidden,
            heads=config.heads,
            horizon=config.horizon,
            spatial_kind=config.temporal_spatial,
            **(
                {
                    "extended": config.temporal_features == "dynamic",
                    "device_features": config.event_device_features,
                }
                if config.model == "event_temporal"
                else {}
            ),
        )
    obs = (
        OBS_DIM
        if config.task == "fault_identification" and not config.observation_channels
        else 0
    )
    bus_obs = OBSERVATION_WIDTH * sum(
        c.level == "bus" for c in config.observation_channels
    )
    branch_obs = OBSERVATION_WIDTH * sum(
        c.level == "branch" for c in config.observation_channels
    )
    solved = config.task == "fault_prediction" and config.fault_post_input == "solved"
    physical = config.physical_features or solved
    dims = (
        NODE_DIM
        + obs
        + bus_obs
        + (PHYSICAL_NODE_DIM if physical else 0)
        + (POST_NODE_DIM if solved else 0)
        + (6 if config.criticality_context_features else 0)
    )
    return build_model(
        config.model,
        node_dim=dims,
        edge_dim=EDGE_DIM
        + branch_obs
        + (PHYSICAL_EDGE_DIM if physical else 0)
        + (3 if config.criticality_context_features else 0),
        **(
            {"physical": physical, "observation_width": obs}
            if config.model == "hetero"
            else {}
        ),
        global_dim=GLOBAL_DIM,
        hidden=config.hidden,
        heads=config.heads,
        fields={
            key: (spec.level, len(spec.channels)) for key, spec in task.fields.items()
        },
    )

"""Batch inference directly from an experiment checkpoint and an unlabeled dataset."""

from pathlib import Path

import torch

from .coverage import window_has_coverage
from .data import DatasetStore
from .domain import device_state
from .experiment_data import (
    checkpoint_config,
    experiment_model,
    model_example,
    normalized_example,
    pack_examples,
    task_samples,
    window_starts,
)
from .observations import observation_coverage
from .operating import operating_topology_issue
from .representations import Standardizer
from .risk import BranchExposure
from .task_inputs import fault_input_view
from .tasks import FAULT_TARGET_CONTRACT, PF_TARGET_CONTRACT, task_for
from .training import CHECKPOINT_FORMAT


@torch.inference_mode()
def infer(workspace: Path, version: str, checkpoint: Path, *, device: str = "cpu"):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format") != CHECKPOINT_FORMAT or "optimizer" in state:
        raise ValueError("inference requires the best.pt selection checkpoint")
    context = state["context"]
    contract = context.get("target_contract")
    config = checkpoint_config(context["config"])
    physical_pf_contracts = {PF_TARGET_CONTRACT, "fixed_controls_physical_pf_v3"}
    modern_fault_contracts = {FAULT_TARGET_CONTRACT, "contingency_solved_controls_v4"}
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but unavailable")
    torch.set_num_threads(config.cpu_threads)
    task = task_for(
        config.task,
        config.horizon,
        pf_objective=config.pf_objective,
        scales=context.get("target_scales"),
        legacy_pf_outputs=contract not in physical_pf_contracts,
    )
    model = experiment_model(config, task)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    normalizer = Standardizer.from_parameters(context["preprocessing"])
    samples = DatasetStore(workspace).load(version)
    temporal = config.task == "cascade"
    excluded_fault = []
    if config.task == "power_flow":
        samples = task_samples(
            samples,
            config,
            inference=True,
            legacy_pf_inputs=contract
            not in physical_pf_contracts | {"fixed_modes_scaled_pf_v2"},
            legacy_slack=contract == "fixed_modes_scaled_pf_v2",
        )
        if config.pf_mode == "stages":
            samples = tuple(
                s
                for s in samples
                if not operating_topology_issue(s.case, s.condition.states)
            )
    elif config.task == "fault_prediction":
        admitted = []
        for sample in samples:
            try:
                view = fault_input_view(
                    sample,
                    config.fault_context,
                    post_input=config.fault_post_input,
                    legacy_post_controls=contract not in modern_fault_contracts,
                )
                if (
                    view.trajectory
                    and view.trajectory.time_axis != config.temporal_axis
                ):
                    raise ValueError(
                        "fault inference time axis differs from the checkpoint"
                    )
            except ValueError as error:
                if config.quality_policy != "exclude":
                    raise
                excluded_fault.append((sample, str(error)))
            else:
                admitted.append(view)
        samples = tuple(admitted)
    elif config.task == "fault_identification" and any(
        s.trajectory and s.trajectory.time_axis != "seconds" for s in samples
    ):
        raise ValueError(
            "fault identification requires a physical observation time axis"
        )
    if config.observation_channels and any(
        c.minimum_coverage for c in config.observation_channels
    ):
        samples = tuple(
            s
            for s in samples
            if all(
                row["meets_minimum"]
                for row in observation_coverage(
                    s,
                    config.observation_channels,
                    s.condition.time_s + config.observation_seconds,
                )
            )
        )
    for sample, reason in excluded_fault:
        for branch in sample.case.branches:
            yield {
                "sample_id": sample.id,
                "entity_id": branch.id,
                "entity_level": "edge",
                "field": "fault_prediction",
                "channel": "fault_prediction",
                "time_axis": config.temporal_axis,
                "input_end_s": None,
                "eligible": False,
                "reason": reason,
                "prediction": None,
            }
    if excluded_fault and not samples:
        return
    exposure = {
        sample.id: BranchExposure(sample)
        for sample in samples
        if temporal and sample.trajectory
    }
    windows = [
        (sample, start)
        for sample in samples
        for start in window_starts(sample, config, inference=True)
        if (not temporal or sample.case.branches)
        if not temporal
        or (
            (
                not config.require_recorded_states
                or not sample.simulation
                or sample.simulation.states_recorded
            )
            and (
                not (config.minimum_window_coverage or config.feature_coverage)
                or window_has_coverage(
                    sample,
                    start,
                    config.history,
                    config.minimum_window_coverage,
                    config.feature_coverage,
                )
            )
        )
    ]
    if not windows:
        raise ValueError(
            "no sample satisfies the inference history and coverage requirements"
        )
    for offset_in in range(0, len(windows), config.batch_size):
        subset = windows[offset_in : offset_in + config.batch_size]
        examples = [
            normalized_example(
                model_example(
                    sample,
                    config,
                    window_start=start,
                    legacy_post_controls=contract not in modern_fault_contracts,
                ),
                normalizer,
                temporal,
            )
            for sample, start in subset
        ]
        packed = pack_examples(examples, config)
        packed = packed.to(device)
        outputs = model(packed)
        if hasattr(task, "decode"):
            outputs = task.decode(outputs, packed)
        for field, spec in task.fields.items():
            values = task.probability(field, outputs[field]).cpu()
            offset = 0
            for (sample, start), example in zip(subset, examples, strict=True):
                devices = (
                    sample.case.buses
                    if spec.level == "node"
                    else sample.case.branches
                    if spec.level == "edge"
                    else sample.case.generators
                    if spec.level == "generator"
                    else ()
                )
                states = sample.condition.states
                if temporal:
                    states = (
                        states
                        | sample.trajectory.frames[start + config.history - 1].states
                    )
                ids = (
                    tuple(item.id for item in devices)
                    if spec.level != "graph"
                    else (sample.id,)
                )
                axis = (
                    sample.power_flow_origin.axis
                    if sample.power_flow_origin
                    else sample.trajectory.time_axis
                    if sample.trajectory
                    else config.temporal_axis
                )
                cutoff = (
                    example.order.input_times[-1]
                    if temporal
                    else sample.condition.time_s + (config.observation_seconds or 0)
                )
                for i, item in enumerate(ids):
                    eligible = (
                        spec.level == "graph"
                        or device_state(devices[i], states).in_service
                    )
                    if temporal:
                        eligible = exposure[sample.id].observed_online(
                            devices[i], start + config.history - 1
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
                            "time_axis": axis,
                            "input_end_s": cutoff if axis == "seconds" else None,
                            **(
                                {"input_end_journal_step": int(cutoff)}
                                if axis == "journal_step"
                                else {}
                            ),
                            **(
                                {
                                    "episode_id": example.order.episode_id,
                                    "window_id": example.order.window_id,
                                    "window_start": start,
                                    "input_start": example.order.input_times[0],
                                }
                                if temporal
                                else {}
                            ),
                            **(
                                {
                                    "pf_case": sample.power_flow_origin.model_dump(
                                        exclude={"result_coordinate", "converged"}
                                    )
                                }
                                if sample.power_flow_origin
                                else {}
                            ),
                            "eligible": eligible,
                            **(
                                {
                                    "reason": "branch or terminal lacks in-service evidence at cutoff"
                                }
                                if temporal and not eligible
                                else {}
                            ),
                            "prediction": value,
                        }
                offset += len(ids)
            if offset != len(values):
                raise ValueError("inference rows do not match graph device IDs")

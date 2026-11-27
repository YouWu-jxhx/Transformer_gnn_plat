"""Entity-aligned prediction export, AC reports and reference probe workflow."""

import math
from dataclasses import asdict

import torch

from .domain import BranchFlow, BusState, GridSnapshot, Power
from .interpretability import (
    ActivationRecorder,
    fit_probe,
    linear_cka,
    load_activations,
    save_activations,
)
from .physics import validate_ac
from .training import batch_to_device


def _physics(sample, predictions):
    point, flows = {}, {}
    invalid = 0
    for bus in sample.case.buses:
        vm, va = predictions["voltage"][bus.id]
        known = sample.snapshot.buses.get(bus.id)
        if vm is None or va is None:
            continue
        if not all(math.isfinite(val) for val in (vm, va)) or vm <= 0:
            invalid += 1
            continue
        point[bus.id] = BusState(
            vm_pu=vm,
            va_rad=va,
            p_mw=known.p_mw if known else None,
            q_mvar=known.q_mvar if known else None,
            effective_kind=known.effective_kind if known else None,
        )
    for branch in sample.case.branches:
        pf, qf, pt, qt = [
            value * sample.case.base_mva if value is not None else None
            for value in predictions["flow"][branch.id]
        ]
        loading = predictions["loading"][branch.id][0]
        if loading is not None and loading < 0:
            invalid += 1
            loading = None
        flows[branch.id] = BranchFlow(
            from_end=Power(p_mw=pf, q_mvar=qf),
            to_end=Power(p_mw=pt, q_mvar=qt),
            loading_fraction=loading,
        )
    prediction = GridSnapshot(
        time_s=sample.snapshot.time_s,
        source="prediction",
        buses=point,
        branches=flows,
        states=sample.snapshot.states,
    )
    report = [
        asdict(item) for item in validate_ac(sample.case, sample.condition, prediction)
    ]
    report.insert(
        0,
        {
            "name": "prediction_value_domain",
            "maximum_error": 1 if invalid else 0,
            "threshold": 0,
            "passed": not invalid,
            "count": len(point) + len(flows) + invalid,
            "reason": f"{invalid} out-of-domain value(s)" if invalid else None,
        },
    )
    return report


def export_outputs(engine, test, task, samples, config):
    rows, physics = [], []
    for outputs, batch in engine.predict(test(0)):
        per_sample = {order.sample_id: {} for order in batch.order}
        for field, values in outputs.items():
            spec = task.fields[field]
            offset = 0
            values = task.probability(field, values)
            truth = batch.targets[field]
            for order in batch.order:
                ids = (
                    order.node_ids
                    if spec.level == "node"
                    else order.edge_ids
                    if spec.level == "edge"
                    else (order.sample_id,)
                )
                per_sample[order.sample_id][field] = {}
                for entity_id in ids:
                    vector = []
                    for i, label in enumerate(spec.channels):
                        valid = bool(truth.mask[offset, i])
                        value = float(values[offset, i]) if valid else None
                        vector.append(value)
                        rows.append(
                            {
                                "sample_id": order.sample_id,
                                "entity_level": spec.level,
                                "entity_id": entity_id,
                                "field": field,
                                "channel": label,
                                "time_s": order.output_times[i]
                                if order.output_times
                                else None,
                                "valid": valid,
                                "prediction": value,
                                "target": float(truth.values[offset, i])
                                if valid
                                else None,
                            }
                        )
                    per_sample[order.sample_id][field][entity_id] = vector
                    offset += 1
            if offset != len(values):
                raise ValueError("prediction row count does not match entity order")
        if config.task == "power_flow":
            for sample_id, predicted in per_sample.items():
                sample = samples[sample_id]
                physics.append(
                    {
                        "sample_id": sample_id,
                        "prediction": _physics(sample, predicted),
                        "reference": [
                            asdict(x)
                            for x in validate_ac(
                                sample.case, sample.condition, sample.snapshot
                            )
                        ],
                    }
                )
    return rows, physics


def run_probes(model, engine, train, test, directory, config):
    fields = {
        f"decoders.{config.task}.embedding": "edge",
        f"decoders.{config.task}.readout": "edge",
    }
    recorder = ActivationRecorder(model, fields)
    matrix = {"train": {}, "test": {}}
    model.eval()
    with torch.inference_mode():
        for part, batches in (("train", train(0)), ("test", test(0))):
            data = matrix[part]
            for batch in batches:
                start = len(recorder.records)
                target = batch.targets[config.task]
                with recorder.capture(
                    batch.order, {name: target.mask[:, 0] for name in fields}
                ):
                    model(batch_to_device(batch.model_input, engine.device))
                for activation in recorder.records[start:]:
                    valid = activation.mask
                    groups = [
                        order.sample_id for order in batch.order for _ in order.edge_ids
                    ]
                    data.setdefault(activation.layer, []).append(
                        (
                            activation.tensor[valid],
                            target.values[valid],
                            [g for g, v in zip(groups, valid, strict=True) if v],
                        )
                    )
    activation_path = directory / "activations.npz"
    save_activations(activation_path, recorder.records)
    reloaded = load_activations(activation_path)
    if len(reloaded) != len(recorder.records) or any(
        not torch.equal(a.tensor, b.tensor) or a.order != b.order
        for a, b in zip(reloaded, recorder.records, strict=True)
    ):
        raise ValueError("activation round trip failed")

    def stack(part, layer):
        rows = matrix[part][layer]
        return (
            torch.cat([row[0] for row in rows]),
            torch.cat([row[1] for row in rows]),
            [group for row in rows for group in row[2]],
        )

    reports = []
    layers = list(fields)
    for layer in layers:
        x, y, ids = stack("train", layer)
        xt, yt, test_ids = stack("test", layer)
        for width in (None, 8):
            probe, report = fit_probe(
                x,
                y,
                xt,
                yt,
                train_ids=ids,
                test_ids=test_ids,
                layer=layer,
                target=config.task,
                source=activation_path.name,
                seed=config.seed,
                classification=True,
                hidden=width,
                epochs=40,
            )
            weight_path = f"probe-{len(reports)}.pt"
            torch.save(probe.state_dict(), directory / weight_path)
            reports.append({**report, "weights": weight_path})
    return {
        "layers": layers,
        "activation_count": len(reloaded),
        "probes": reports,
        "linear_cka": linear_cka(
            stack("test", layers[0])[0], stack("test", layers[1])[0]
        ),
    }

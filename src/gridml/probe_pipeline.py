"""Train probes and compare named activations using explicit per-entity alignment."""

from collections import defaultdict
from dataclasses import replace

import torch

from .interpretability import (
    ActivationRecorder,
    LayerProbe,
    ProbeSettings,
    ProbeTarget,
    fit_probe,
    linear_cka,
    load_activations,
    save_activations,
)
from .training import batch_to_device


def default_probes(task_name):
    return ProbeSettings(
        layers=tuple(
            LayerProbe(
                layer=f"decoders.{task_name}.{layer}",
                level="edge",
                targets=(
                    ProbeTarget(
                        field=task_name, channel=task_name, classification=True
                    ),
                ),
            )
            for layer in ("embedding", "readout")
        )
    )


def _target(batch, task, layer, target):
    if target.field == "event":
        events = getattr(batch.model_input, "events", None)
        if layer.level != "event" or events is None:
            raise ValueError("event target requires an EventEncoder layer")
        if target.channel == "offset":
            values = events.offset_s
        elif target.channel == "is_branch_trip":
            values = torch.tensor(
                [
                    event.kind in {"branch_trip", "line_trip"}
                    for rows in events.records
                    for event in rows
                ],
                dtype=torch.float32,
            )
        else:
            raise ValueError(f"unknown event target: {target.channel}")
        return values, torch.ones_like(values, dtype=torch.bool)
    field = task.fields.get(target.field)
    if (
        field is None
        or field.level != layer.level
        or target.channel not in field.channels
    ):
        raise ValueError(
            f"{layer.layer} target does not match task entity layout: {target.field}.{target.channel}"
        )
    rank = field.channels.index(target.channel)
    labels = batch.targets[target.field]
    return labels.values[:, rank], labels.mask[:, rank]


def _stack(parts):
    return (
        torch.cat([row[0] for row in parts]),
        torch.cat([row[1] for row in parts]),
        [key for row in parts for key in row[2]],
    )


def run_probes(model, engine, train, test, directory, config):
    settings = config.probes or default_probes(config.task)
    recorder = ActivationRecorder(model, settings.layers)
    specs = {spec.layer: spec for spec in settings.layers}
    matrices = {"train": defaultdict(list), "test": defaultdict(list)}
    repr_test = defaultdict(dict)
    model.eval()
    with torch.inference_mode():
        for partition, batches in (("train", train(0)), ("test", test(0))):
            for batch in batches:
                start = len(recorder.records)
                with recorder.capture(
                    batch.order, packed=batch.model_input, partition=partition
                ):
                    model(batch_to_device(batch.model_input, engine.device))
                for index, activation in enumerate(recorder.records[start:], start):
                    spec = specs[activation.layer]
                    target_masks = {}
                    valid = (
                        activation.mask
                        if activation.mask is not None
                        else torch.ones(len(activation.rows), dtype=torch.bool)
                    )
                    if activation.tensor.ndim != 2:
                        raise ValueError(
                            f"{activation.layer} must be a row-feature matrix for CKA/probes"
                        )
                    if partition == "test":
                        for row, features, keep in zip(
                            activation.rows, activation.tensor, valid, strict=True
                        ):
                            if keep:
                                repr_test[spec.layer][row] = features
                    for target in spec.targets:
                        values, target_mask = _target(batch, engine.task, spec, target)
                        use = valid & target_mask
                        target_masks[f"{target.field}.{target.channel}"] = use
                        matrices[partition][
                            (spec.layer, target.field, target.channel)
                        ].append(
                            (
                                activation.tensor[use],
                                values[use],
                                [
                                    row.sample_id
                                    for row, keep in zip(
                                        activation.rows, use, strict=True
                                    )
                                    if keep
                                ],
                            )
                        )
                    if target_masks:
                        recorder.records[index] = replace(
                            activation, target_masks=target_masks
                        )
    activation_path = directory / "activations.npz"
    save_activations(activation_path, recorder.records)
    reloaded = load_activations(activation_path)
    if len(reloaded) != len(recorder.records) or any(
        not torch.equal(a.tensor, b.tensor) or a.order != b.order or a.rows != b.rows
        for a, b in zip(reloaded, recorder.records, strict=True)
    ):
        raise ValueError("activation round trip failed")

    reports = []
    for spec in settings.layers:
        for target in spec.targets:
            key = (spec.layer, target.field, target.channel)
            x, y, ids = _stack(matrices["train"][key])
            xt, yt, test_ids = _stack(matrices["test"][key])
            if not ids or not test_ids:
                reports.append(
                    {
                        "layer": spec.layer,
                        "target": f"{target.field}.{target.channel}",
                        "status": "no_valid_train_or_test_rows",
                    }
                )
                continue
            for width in settings.widths:
                probe, report = fit_probe(
                    x,
                    y,
                    xt,
                    yt,
                    train_ids=ids,
                    test_ids=test_ids,
                    layer=spec.layer,
                    target=f"{target.field}.{target.channel}",
                    source=activation_path.name,
                    seed=config.seed,
                    classification=target.classification,
                    hidden=width,
                    epochs=settings.epochs,
                    learning_rate=settings.learning_rate,
                )
                weight_path = f"probe-{len(reports)}.pt"
                torch.save(probe.state_dict(), directory / weight_path)
                reports.append({**report, "weights": weight_path})

    similarities = []
    layers = list(specs)
    for index, left in enumerate(layers):
        for right in layers[index + 1 :]:
            a, b = repr_test[left], repr_test[right]
            keys = [key for key in a if key in b]
            value = None
            if len(keys) > 1:
                try:
                    value = linear_cka(
                        torch.stack([a[k] for k in keys]),
                        torch.stack([b[k] for k in keys]),
                    )
                except ValueError:
                    pass
            similarities.append(
                {
                    "left": left,
                    "right": right,
                    "aligned_rows": len(keys),
                    "linear_cka": value,
                }
            )
    return {
        "layers": layers,
        "activation_count": len(reloaded),
        "probes": reports,
        "similarity": similarities,
        "linear_cka": similarities[0]["linear_cka"] if similarities else None,
    }

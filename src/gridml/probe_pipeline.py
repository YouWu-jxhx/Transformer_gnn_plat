"""Train probes and compare named activations using explicit per-entity alignment."""

from collections import defaultdict
from dataclasses import replace

import torch

from . import metrics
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


def run_probes(model, engine, train, validation, test, directory, config):
    settings = config.probes or default_probes(config.task)
    recorder = ActivationRecorder(model, settings.layers)
    specs = {spec.layer: spec for spec in settings.layers}
    matrices = {key: defaultdict(list) for key in ("train", "validation", "test")}
    repr_test = defaultdict(dict)
    model.eval()
    with torch.inference_mode():
        for partition, batches in (
            ("train", train(0)),
            ("validation", validation(0)),
            ("test", test(0)),
        ):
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
    validation_path = directory / "activations-validation.npz"
    reloaded = []
    for path, is_validation in ((activation_path, False), (validation_path, True)):
        rows = [
            row
            for row in recorder.records
            if (row.partition == "validation") == is_validation
        ]
        save_activations(path, rows)
        restored = load_activations(path)
        if len(restored) != len(rows) or any(
            not torch.equal(a.tensor, b.tensor)
            or a.order != b.order
            or a.rows != b.rows
            for a, b in zip(restored, rows, strict=True)
        ):
            raise ValueError("activation round trip failed")
        reloaded.extend(restored)

    reports = []
    for spec in settings.layers:
        for target in spec.targets:
            key = (spec.layer, target.field, target.channel)
            if any(not matrices[part][key] for part in matrices):
                raise ValueError(
                    f"probe layer {spec.layer} was not observed in every partition"
                )
            x, y, ids = _stack(matrices["train"][key])
            xv, yv, validation_ids = _stack(matrices["validation"][key])
            xt, yt, test_ids = _stack(matrices["test"][key])
            if not ids or not validation_ids or not test_ids:
                reports.append(
                    {
                        "layer": spec.layer,
                        "target": f"{target.field}.{target.channel}",
                        "status": "missing_train_validation_or_test_labels",
                    }
                )
                continue
            if (
                set(ids) & set(validation_ids)
                or set(ids) & set(test_ids)
                or set(validation_ids) & set(test_ids)
            ):
                raise ValueError("probe partitions share sample IDs")
            candidates = []
            measure = "brier" if target.classification else "rmse"
            for width in settings.widths:
                probe, record = fit_probe(
                    x,
                    y,
                    xv,
                    yv,
                    train_ids=ids,
                    test_ids=validation_ids,
                    layer=spec.layer,
                    target=f"{target.field}.{target.channel}",
                    source=activation_path.name,
                    seed=config.seed,
                    classification=target.classification,
                    hidden=width,
                    epochs=settings.epochs,
                    learning_rate=settings.learning_rate,
                )
                candidates.append((probe, record))
            adequate = not target.classification or len(torch.unique(yv)) == 2
            winner = min(
                range(len(candidates)),
                key=lambda i: (
                    candidates[i][1]["metrics"][measure] if adequate else 0.0,
                    settings.widths[i] or 0,
                ),
            )
            reason = (
                f"minimum_validation_{measure}"
                if adequate
                else "simplest_prespecified_validation_single_class"
            )
            for i, (probe, record) in enumerate(candidates):
                validation_score = record.pop("metrics")
                record.update(
                    validation_ids=record.pop("test_ids"),
                    validation_metrics=validation_score,
                    test_ids=(),
                    metrics=None,
                    selected=i == winner,
                    selection=reason,
                )
                if i == winner:
                    prep = record["preprocessing"]
                    normalized = (
                        xt.float() - torch.tensor(prep["center"])
                    ) / torch.tensor(prep["scale"])
                    with torch.inference_mode():
                        output = probe(normalized)
                        score = (
                            metrics.binary(yt.numpy(), output.sigmoid().numpy())
                            if target.classification
                            else metrics.regression(yt.numpy(), output.numpy())
                        )
                    weight_path = f"probe-{len(reports)}.pt"
                    torch.save(probe.state_dict(), directory / weight_path)
                    record.update(metrics=score, test_ids=test_ids, weights=weight_path)
                reports.append(record)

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
        "validation_activations": validation_path.name,
        "probes": reports,
        "similarity": similarities,
        "linear_cka": similarities[0]["linear_cka"] if similarities else None,
    }

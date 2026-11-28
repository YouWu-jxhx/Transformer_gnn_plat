"""Named-layer activation recording, probes, and scoped interventions."""

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import Field, model_validator
from torch import Tensor, nn

from .contracts import EntityOrder
from .domain import Record
from .metrics import binary, regression


class ProbeTarget(Record):
    field: str
    channel: str
    classification: bool = False


class LayerProbe(Record):
    layer: str
    level: Literal["node", "edge", "graph", "event"]
    layout: Literal["rows", "tuple_rows", "dense_nodes", "tuple_dense_nodes"] = "rows"
    per_frame: bool = False
    targets: tuple[ProbeTarget, ...] = ()

    @model_validator(mode="after")
    def validate_layout(self):
        if "dense_nodes" in self.layout and self.level != "node":
            raise ValueError("dense attention activations are node rows")
        if self.level == "event" and self.per_frame:
            raise ValueError("EventEncoder is invoked once over all historical events")
        return self


class ProbeSettings(Record):
    layers: tuple[LayerProbe, ...] = Field(min_length=1)
    widths: tuple[int | None, ...] = (None, 8)
    epochs: int = Field(default=40, ge=1)
    learning_rate: float = Field(default=0.02, gt=0)

    @model_validator(mode="after")
    def unique_layers(self):
        if len({spec.layer for spec in self.layers}) != len(self.layers):
            raise ValueError(
                "combine targets on the same layer into a single specification"
            )
        if (
            not self.widths
            or len(set(self.widths)) != len(self.widths)
            or any(width is not None and width < 1 for width in self.widths)
        ):
            raise ValueError(
                "probe widths must be distinct and positive or null for a linear probe"
            )
        return self


@dataclass(frozen=True)
class ActivationRow:
    sample_id: str
    entity_id: str
    coordinate: float | None
    time_axis: str
    device_id: str | None = None
    window_id: str | None = None


@dataclass(frozen=True)
class Activation:
    layer: str
    call: int
    tensor: Tensor
    order: tuple[EntityOrder, ...]
    level: str
    mask: Tensor | None = None
    rows: tuple[ActivationRow, ...] = ()
    frame: int | None = None
    partition: str | None = None
    targets: tuple[str, ...] = ()
    target_masks: dict[str, Tensor] | None = None


def named_layer(model: nn.Module, name: str) -> nn.Module:
    try:
        return dict(model.named_modules())[name]
    except KeyError as error:
        raise ValueError(f"unknown model layer {name!r}") from error


class ActivationRecorder:
    def __init__(
        self, model: nn.Module, layers: dict[str, str] | tuple[LayerProbe, ...]
    ):
        self.strict_calls = not isinstance(layers, dict)
        specs = (
            tuple(LayerProbe(layer=name, level=level) for name, level in layers.items())
            if isinstance(layers, dict)
            else layers
        )
        self.layers = {
            spec.layer: (named_layer(model, spec.layer), spec) for spec in specs
        }
        self.records: list[Activation] = []
        self.calls = dict.fromkeys(self.layers, 0)

    @contextmanager
    def capture(
        self,
        order: tuple[EntityOrder, ...],
        masks: dict[str, Tensor] | None = None,
        *,
        packed=None,
        partition: str | None = None,
    ):
        handles = []
        invocations = dict.fromkeys(self.layers, 0)

        def hook(name, spec):
            def collect(_module, _args, output):
                frame = invocations[name] if spec.per_frame else None
                invocations[name] += 1
                event_batch = getattr(packed, "events", None)
                if spec.level == "event":
                    if event_batch is None:
                        raise ValueError(f"{name} needs an indexed event batch")
                    rows = tuple(
                        ActivationRow(
                            entry.sample_id,
                            event.id,
                            event.time_s,
                            entry.time_axis,
                            event.device_id,
                            entry.window_id,
                        )
                        for entry, events in zip(
                            order, event_batch.records, strict=True
                        )
                        for event in events
                    )
                else:
                    rows = activation_rows(order, spec.level, frame)
                if spec.layout.startswith("tuple_"):
                    if not isinstance(output, tuple) or not output:
                        raise ValueError(
                            f"{name} must return a tuple with tensor first"
                        )
                    output = output[0]
                if not isinstance(output, Tensor):
                    raise ValueError(
                        f"{name} must return a tensor for its configured layout"
                    )
                if spec.layout.endswith("dense_nodes"):
                    if (
                        output.ndim != 3
                        or len(output) != len(order)
                        or any(output.size(1) < len(entry.node_ids) for entry in order)
                    ):
                        raise ValueError(f"{name} does not align to padded node rows")
                    output = torch.cat(
                        [
                            output[i, : len(entry.node_ids)]
                            for i, entry in enumerate(order)
                        ]
                    )
                if not output.ndim or len(output) != len(rows):
                    raise ValueError(
                        f"{name} output does not align to {spec.level} entities"
                    )
                mask = masks.get(name) if masks else None
                if mask is None and packed is not None:
                    if frame is not None:
                        graph = packed.frames[frame]
                    elif hasattr(packed, "frames"):
                        graph = packed.frames[-1]
                    else:
                        graph = packed
                    if spec.level == "node":
                        mask = getattr(graph, "node_present", None)
                    elif spec.level == "edge":
                        mask = getattr(graph, "branch_present", None)
                if mask is not None and (
                    mask.dtype != torch.bool or len(mask) != len(rows)
                ):
                    raise ValueError(f"{name} activation mask is invalid")
                if output.dtype == torch.bfloat16:
                    output = output.float()
                self.records.append(
                    Activation(
                        name,
                        self.calls[name],
                        output.detach().cpu().clone(),
                        order,
                        spec.level,
                        mask.detach().cpu().clone() if mask is not None else None,
                        rows,
                        frame,
                        partition,
                        tuple(f"{t.field}.{t.channel}" for t in spec.targets),
                    )
                )
                self.calls[name] += 1

            return collect

        try:
            for name, (layer, spec) in self.layers.items():
                handles.append(layer.register_forward_hook(hook(name, spec)))
            yield self
            for name, (_, spec) in self.layers.items():
                expected = len(order[0].input_times) if spec.per_frame else 1
                if self.strict_calls and invocations[name] != expected:
                    raise ValueError(
                        f"{name} was called {invocations[name]} times; expected {expected}"
                    )
        finally:
            for handle in handles:
                handle.remove()


def activation_rows(order, level, frame=None):
    rows = []
    for entry in order:
        ids = (
            entry.node_ids
            if level == "node"
            else entry.edge_ids
            if level == "edge"
            else (entry.sample_id,)
        )
        if frame is not None and not 0 <= frame < len(entry.input_times):
            raise ValueError("activation call exceeded the declared history")
        coordinate = entry.input_times[frame] if frame is not None else None
        rows.extend(
            ActivationRow(
                entry.sample_id,
                key,
                coordinate,
                entry.time_axis,
                window_id=entry.window_id,
            )
            for key in ids
        )
    return tuple(rows)


def save_activations(path: Path, records: list[Activation]) -> None:
    metadata = []
    arrays = {}
    for i, record in enumerate(records):
        name = f"activation_{i}"
        mask = f"mask_{i}" if record.mask is not None else None
        arrays[name] = record.tensor.numpy()
        if mask:
            arrays[mask] = record.mask.numpy()
        target_masks = {}
        for j, (target, tensor) in enumerate((record.target_masks or {}).items()):
            key = f"target_mask_{i}_{j}"
            arrays[key] = tensor.numpy()
            target_masks[target] = key
        metadata.append(
            {
                "layer": record.layer,
                "call": record.call,
                "level": record.level,
                "order": [asdict(order) for order in record.order],
                "tensor": name,
                "shape": list(record.tensor.shape),
                "mask": mask,
                "rows": [asdict(row) for row in record.rows],
                "frame": record.frame,
                "partition": record.partition,
                "targets": record.targets,
                "target_masks": target_masks,
            }
        )
    with path.open("wb") as stream:
        np.savez_compressed(stream, metadata=np.array(json.dumps(metadata)), **arrays)


def load_activations(path: Path) -> list[Activation]:
    records = []
    with np.load(path, allow_pickle=False) as archive:
        for item in json.loads(archive["metadata"].item()):
            tensor = torch.from_numpy(archive[item["tensor"]])
            order = tuple(
                EntityOrder(
                    value["sample_id"],
                    tuple(value["node_ids"]),
                    tuple(value["edge_ids"]),
                    tuple(value["input_times"]),
                    tuple(value["output_times"]),
                    value.get("time_axis", "seconds"),
                    value.get("episode_id"),
                    value.get("window_start"),
                    tuple(value.get("generator_ids", ())),
                )
                for value in item["order"]
            )
            if list(tensor.shape) != item["shape"]:
                raise ValueError("activation shape mismatch")
            records.append(
                Activation(
                    item["layer"],
                    item["call"],
                    tensor,
                    order,
                    item["level"],
                    torch.from_numpy(archive[item["mask"]]) if item["mask"] else None,
                    tuple(ActivationRow(**row) for row in item.get("rows", ())),
                    item.get("frame"),
                    item.get("partition"),
                    tuple(item.get("targets", ())),
                    {
                        name: torch.from_numpy(archive[key])
                        for name, key in item.get("target_masks", {}).items()
                    }
                    or None,
                )
            )
    return records


@contextmanager
def intervene(model: nn.Module, layer: str, transform):
    handle = named_layer(model, layer).register_forward_hook(
        lambda _module, _args, out: transform(out)
    )
    try:
        yield
    finally:
        handle.remove()


def linear_cka(left: Tensor, right: Tensor) -> float:
    if left.ndim != 2 or right.ndim != 2 or len(left) < 2 or len(left) != len(right):
        raise ValueError("CKA inputs need two aligned matrices with at least two rows")
    x, y = left.double(), right.double()
    x, y = x - x.mean(0), y - y.mean(0)
    denominator = (x.T @ x).norm() * (y.T @ y).norm()
    if denominator == 0 or not torch.isfinite(denominator):
        raise ValueError("constant or invalid activations")
    return float((x.T @ y).square().sum() / denominator)


def fit_probe(
    train_x,
    train_y,
    test_x,
    test_y,
    *,
    train_ids,
    test_ids,
    layer: str,
    target: str,
    source: str,
    classification=False,
    hidden: int | None = None,
    epochs=100,
    seed=0,
    learning_rate=0.02,
):
    train_ids, test_ids = tuple(train_ids), tuple(test_ids)
    if (
        len(train_ids) != len(train_x)
        or len(test_ids) != len(test_x)
        or not train_ids
        or not test_ids
        or set(train_ids) & set(test_ids)
    ):
        raise ValueError(
            "probe rows need a disjoint train and test sample/group alignment"
        )
    x, y = train_x.detach().cpu().float(), train_y.detach().cpu().float().reshape(-1, 1)
    xt, yt = test_x.detach().cpu().float(), test_y.detach().cpu().float().reshape(-1, 1)
    if (
        epochs < 1
        or learning_rate <= 0
        or (hidden is not None and hidden < 1)
        or x.ndim != 2
        or xt.ndim != 2
        or x.shape[1] != xt.shape[1]
        or len(x) != len(y)
        or len(xt) != len(yt)
        or not all(torch.isfinite(t).all() for t in (x, y, xt, yt))
    ):
        raise ValueError("invalid probe tensors or hyperparameters")
    if classification and not all(((t == 0) | (t == 1)).all() for t in (y, yt)):
        raise ValueError("classification probe requires hard binary targets")
    center = x.mean(0)
    std = x.std(0, unbiased=False)
    scale = torch.where(std > 1e-8, std, 1)
    x, xt = (x - center) / scale, (xt - center) / scale
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = (
            nn.Sequential(
                nn.Linear(x.shape[1], hidden), nn.GELU(), nn.Linear(hidden, 1)
            )
            if hidden
            else nn.Linear(x.shape[1], 1)
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.BCEWithLogitsLoss() if classification else nn.MSELoss()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            criterion(model(x), y).backward()
            optimizer.step()
        with torch.inference_mode():
            output = model(xt)
            report = (
                binary(yt.numpy(), output.sigmoid().numpy())
                if classification
                else regression(yt.numpy(), output.numpy())
            )
    return model, {
        "layer": layer,
        "target": target,
        "source": source,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "classification": classification,
        "hidden": hidden,
        "epochs": epochs,
        "seed": seed,
        "learning_rate": learning_rate,
        "preprocessing": {"center": center.tolist(), "scale": scale.tolist()},
        "metrics": report,
    }


@torch.inference_mode()
def paired_intervention(
    model,
    spec: LayerProbe,
    donor_input,
    recipient_input,
    donor_order: EntityOrder,
    recipient_order: EntityOrder,
    *,
    entity_ids: tuple[str, ...],
    frame: int | None = None,
):
    """Patch explicit, identity-aligned rows of a tensor-returning layer for one graph pair."""
    if (
        spec.layout != "rows"
        or spec.level not in {"node", "edge"}
        or spec.per_frame != (frame is not None)
    ):
        raise ValueError(
            "paired patching requires node/edge rows and an explicit frame for temporal layers"
        )
    if not entity_ids or len(set(entity_ids)) != len(entity_ids):
        raise ValueError("name distinct entity IDs to patch")
    previous = model.training
    model.eval()
    try:
        recorder = ActivationRecorder(model, (spec,))
        with recorder.capture((donor_order,), packed=donor_input):
            model(donor_input)
        donor = next(
            (record for record in recorder.records if record.frame == frame), None
        )
        recorder = ActivationRecorder(model, (spec,))
        with recorder.capture((recipient_order,), packed=recipient_input):
            baseline = model(recipient_input)
        recipient = next(
            (record for record in recorder.records if record.frame == frame), None
        )
        if (
            donor is None
            or recipient is None
            or donor.tensor.shape[1:] != recipient.tensor.shape[1:]
        ):
            raise ValueError("missing or incompatible donor/recipient activations")
        donor_rows = {row.entity_id: i for i, row in enumerate(donor.rows)}
        recipient_rows = {row.entity_id: i for i, row in enumerate(recipient.rows)}
        left, right = [], []
        for entity_id in entity_ids:
            if entity_id not in donor_rows or entity_id not in recipient_rows:
                raise ValueError(
                    f"patch entity missing from either sample: {entity_id}"
                )
            i, j = donor_rows[entity_id], recipient_rows[entity_id]
            if (donor.rows[i].coordinate, donor.rows[i].time_axis) != (
                recipient.rows[j].coordinate,
                recipient.rows[j].time_axis,
            ):
                raise ValueError("donor and recipient coordinates differ")
            if (donor.mask is not None and not donor.mask[i]) or (
                recipient.mask is not None and not recipient.mask[j]
            ):
                raise ValueError(f"patch entity is masked: {entity_id}")
            left.append(i)
            right.append(j)
        invocation = 0
        changed_here = []

        def patch(output):
            nonlocal invocation
            current = invocation
            invocation += 1
            if current != (frame or 0):
                return output
            updated = output.clone()
            updated[right] = donor.tensor[left].to(output)
            changed_here.extend(
                (updated != output)
                .reshape(len(updated), -1)
                .any(dim=1)
                .nonzero()
                .flatten()
                .tolist()
            )
            if set(changed_here) - set(right):
                raise ValueError("patch changed undeclared activation rows")
            return updated

        with intervene(model, spec.layer, patch):
            revised = model(recipient_input)
        if invocation == 0 or (frame is not None and invocation <= frame):
            raise ValueError(
                "intervention layer was not invoked at the requested frame"
            )
        differences = {}
        for key, value in baseline.items():
            delta = (revised[key] - value).detach().abs()
            differences[key] = {
                "max_abs": float(delta.max()) if delta.numel() else 0.0,
                "mean_abs": float(delta.mean()) if delta.numel() else 0.0,
                "changed_output_rows": int(delta.flatten(start_dim=1).any(dim=1).sum())
                if delta.ndim > 1
                else int(delta.count_nonzero()),
            }
        return {
            "layer": spec.layer,
            "frame": frame,
            "entity_ids": list(entity_ids),
            "donor_sample": donor_order.sample_id,
            "recipient_sample": recipient_order.sample_id,
            "changed_at_patch": [recipient.rows[i].entity_id for i in changed_here],
            "output_differences": differences,
        }
    finally:
        model.train(previous)

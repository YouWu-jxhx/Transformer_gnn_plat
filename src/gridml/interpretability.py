"""Named-layer activation recording, probes, and scoped interventions."""

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .contracts import EntityOrder
from .metrics import binary, regression


@dataclass(frozen=True)
class Activation:
    layer: str
    call: int
    tensor: Tensor
    order: tuple[EntityOrder, ...]
    level: str
    mask: Tensor | None = None


def named_layer(model: nn.Module, name: str) -> nn.Module:
    try:
        return dict(model.named_modules())[name]
    except KeyError as error:
        raise ValueError(f"unknown model layer {name!r}") from error


class ActivationRecorder:
    def __init__(self, model: nn.Module, layers: dict[str, str]):
        self.layers = {
            name: (named_layer(model, name), level) for name, level in layers.items()
        }
        if any(
            level not in {"node", "edge", "graph"} for _, level in self.layers.values()
        ):
            raise ValueError("activation level must be node, edge or graph")
        self.records: list[Activation] = []

    @contextmanager
    def capture(
        self, order: tuple[EntityOrder, ...], masks: dict[str, Tensor] | None = None
    ):
        handles = []

        def hook(name, level):
            def collect(_module, _args, output):
                size = sum(
                    len(entry.node_ids)
                    if level == "node"
                    else len(entry.edge_ids)
                    if level == "edge"
                    else 1
                    for entry in order
                )
                if (
                    not isinstance(output, Tensor)
                    or not output.ndim
                    or len(output) != size
                ):
                    raise ValueError(
                        f"{name} output does not align to {level} entities"
                    )
                mask = masks.get(name) if masks else None
                if mask is not None and (mask.dtype != torch.bool or len(mask) != size):
                    raise ValueError(f"{name} activation mask is invalid")
                self.records.append(
                    Activation(
                        name,
                        sum(record.layer == name for record in self.records),
                        output.detach().cpu().clone(),
                        order,
                        level,
                        mask.detach().cpu().clone() if mask is not None else None,
                    )
                )

            return collect

        try:
            for name, (layer, level) in self.layers.items():
                handles.append(layer.register_forward_hook(hook(name, level)))
            yield self
        finally:
            for handle in handles:
                handle.remove()


def save_activations(path: Path, records: list[Activation]) -> None:
    metadata = []
    arrays = {}
    for i, record in enumerate(records):
        name = f"activation_{i}"
        mask = f"mask_{i}" if record.mask is not None else None
        arrays[name] = record.tensor.numpy()
        if mask:
            arrays[mask] = record.mask.numpy()
        metadata.append(
            {
                "layer": record.layer,
                "call": record.call,
                "level": record.level,
                "order": [asdict(order) for order in record.order],
                "tensor": name,
                "shape": list(record.tensor.shape),
                "mask": mask,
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

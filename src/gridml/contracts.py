"""Tensor contracts shared by research tasks and training."""

from dataclasses import dataclass
from typing import Any, Protocol

from torch import Tensor


@dataclass(frozen=True)
class Target:
    values: Tensor
    mask: Tensor
    weight: Tensor | None = None

    def to(self, device):
        return Target(
            self.values.to(device),
            self.mask.to(device),
            self.weight.to(device) if self.weight is not None else None,
        )


@dataclass(frozen=True)
class FieldSpec:
    level: str
    channels: tuple[str, ...]


@dataclass(frozen=True)
class EntityOrder:
    sample_id: str
    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    input_times: tuple[float, ...] = ()
    output_times: tuple[float | None, ...] = ()
    time_axis: str = "seconds"
    episode_id: str | None = None
    window_start: int | None = None
    generator_ids: tuple[str, ...] = ()

    @property
    def window_id(self):
        return (
            None
            if self.window_start is None
            else f"{self.sample_id}@{self.window_start}"
        )


@dataclass(frozen=True)
class Batch:
    model_input: Any
    targets: dict[str, Target]
    order: tuple[EntityOrder, ...]
    context: Any = None


class Task(Protocol):
    def loss(
        self, outputs: dict[str, Tensor], targets: dict[str, Target]
    ) -> Tensor: ...

    def metrics(
        self, outputs: dict[str, Tensor], targets: dict[str, Target]
    ) -> dict: ...

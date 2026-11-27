"""Tensor contracts shared by research tasks and training."""

from dataclasses import dataclass
from typing import Any, Protocol

from torch import Tensor


@dataclass(frozen=True)
class Target:
    values: Tensor
    mask: Tensor

    def to(self, device):
        return Target(self.values.to(device), self.mask.to(device))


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
    output_times: tuple[float, ...] = ()
    time_axis: str = "seconds"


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

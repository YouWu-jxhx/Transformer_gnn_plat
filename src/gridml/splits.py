"""Independent group-aware and chronological data partitions."""

import math
import random
from collections import defaultdict
from typing import Literal

from pydantic import Field, model_validator

from .domain import Record

Strategy = Literal[
    "random",
    "group",
    "episode",
    "initial_fault",
    "operating_condition",
    "topology",
    "network_case",
    "temporal",
]


class SplitEntry(Record):
    id: str
    groups: dict[str, str] = Field(default_factory=dict)
    input_start: float = 0
    target_end: float = 0

    @model_validator(mode="after")
    def time_order(self):
        if self.input_start > self.target_end:
            raise ValueError("input_start follows target_end")
        return self


class Split(Record):
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    dropped: tuple[str, ...] = ()
    strategy: Strategy
    seed: int


def audit_split(
    entries: list[SplitEntry],
    split: Split,
    independent: tuple[str, ...] = (),
) -> None:
    by_id = {entry.id: entry for entry in entries}
    if len(by_id) != len(entries):
        raise ValueError("duplicate sample ID")
    partitions = (split.train, split.validation, split.test)
    seen = set()
    for partition in (*partitions, split.dropped):
        ids = set(partition)
        if len(ids) != len(partition) or ids & seen or not ids <= by_id.keys():
            raise ValueError("split contains duplicate or unknown sample IDs")
        seen.update(ids)
    if seen != by_id.keys() or not all(partitions):
        raise ValueError("split membership is incomplete or a partition is empty")
    for group in independent:
        owners = {}
        for index, partition in enumerate(partitions):
            for sample_id in partition:
                value = by_id[sample_id].groups.get(group)
                if value is None:
                    continue
                if owners.setdefault(value, index) != index:
                    raise ValueError(f"{group} {value!r} crosses partitions")
    if split.strategy == "temporal":
        for earlier, later in zip(partitions, partitions[1:]):
            if max(by_id[key].target_end for key in earlier) >= min(
                by_id[key].input_start for key in later
            ):
                raise ValueError("chronological information windows overlap")


def make_split(
    entries: list[SplitEntry],
    strategy: Strategy = "random",
    seed: int = 0,
    fractions=(0.6, 0.2, 0.2),
    *,
    group_key: str | None = None,
    cutoffs: tuple[float, float] | None = None,
    independent: tuple[str, ...] = ("episode", "source_group"),
) -> Split:
    dropped = []
    if strategy == "temporal":
        if (
            cutoffs is None
            or not all(map(math.isfinite, cutoffs))
            or cutoffs[0] >= cutoffs[1]
        ):
            raise ValueError("temporal split requires two finite increasing cutoffs")
        first, second = cutoffs
        train, validation, test = [], [], []
        for entry in sorted(entries, key=lambda e: (e.input_start, e.id)):
            if entry.target_end < first:
                train.append(entry.id)
            elif first <= entry.input_start and entry.target_end < second:
                validation.append(entry.id)
            elif second <= entry.input_start:
                test.append(entry.id)
            else:
                dropped.append(entry.id)
    else:
        if (
            len(fractions) != 3
            or not all(0 < part < 1 for part in fractions)
            or not math.isclose(sum(fractions), 1)
        ):
            raise ValueError("three positive split fractions must sum to one")
        key = (
            None
            if strategy == "random"
            else group_key
            if strategy == "group"
            else strategy
        )
        if strategy == "group" and not key:
            raise ValueError("group split needs a group key")
        groups = defaultdict(list)
        for entry in sorted(entries, key=lambda entry: entry.id):
            value = entry.id if key is None else entry.groups.get(key)
            if value is None:
                raise ValueError(f"sample {entry.id!r} lacks {key!r} membership")
            groups[value].append(entry.id)
        keys = sorted(groups)
        if len(keys) < 3:
            raise ValueError("need at least three independent groups or samples")
        random.Random(seed).shuffle(keys)
        ntrain = min(len(keys) - 2, max(1, round(fractions[0] * len(keys))))
        nval = min(len(keys) - ntrain - 1, max(1, round(fractions[1] * len(keys))))
        keyed = keys[:ntrain], keys[ntrain : ntrain + nval], keys[ntrain + nval :]
        train, validation, test = (
            [sample for g in part for sample in groups[g]] for part in keyed
        )
        if key is not None:
            independent = (*independent, key)
    split = Split(
        train=tuple(train),
        validation=tuple(validation),
        test=tuple(test),
        dropped=tuple(dropped),
        strategy=strategy,
        seed=seed,
    )
    audit_split(entries, split, independent)
    return split

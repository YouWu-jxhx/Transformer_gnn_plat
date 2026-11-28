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
    "installed_structure",
    "network_case",
    "network_size",
    "temporal",
]


class SplitEntry(Record):
    id: str
    groups: dict[str, str] = Field(default_factory=dict)
    input_start: float = 0
    input_end: float | None = None
    target_end: float = 0

    @model_validator(mode="after")
    def time_order(self):
        boundary = self.input_start if self.input_end is None else self.input_end
        if not self.input_start <= boundary <= self.target_end:
            raise ValueError("expected input_start <= input_end <= target_end")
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
    coalesce: bool = False,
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
        if coalesce:
            parent = {sample.id: sample.id for sample in entries}

            def root(sample_id):
                while parent[sample_id] != sample_id:
                    sample_id = parent[sample_id]
                return sample_id

            owners = {}
            factors = (*independent, key) if key else independent
            for entry in sorted(entries, key=lambda sample: sample.id):
                for factor in factors:
                    value = entry.groups.get(factor)
                    if value is not None:
                        other = owners.setdefault((factor, value), entry.id)
                        a, b = root(other), root(entry.id)
                        if a != b:
                            parent[max(a, b)] = min(a, b)
            components = defaultdict(list)
            for entry in sorted(entries, key=lambda sample: sample.id):
                components[root(entry.id)].append(entry)
            groups = {
                min(row.groups[key] if key else row.id for row in component): [
                    row.id for row in component
                ]
                for component in components.values()
            }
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


def _overlap(first, second):
    """Report intersection across any two closed information windows."""
    i = j = 0
    left, right = sorted(first), sorted(second)
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        if max(a[0], b[0]) <= min(a[1], b[1]):
            return True
        if a[1] < b[1]:
            i += 1
        else:
            j += 1
    return False


def describe_split(entries, split, group_key=None, *, axis="seconds"):
    by_id = {entry.id: entry for entry in entries}
    names = ("train", "validation", "test")
    partitions = {name: [by_id[key] for key in getattr(split, name)] for name in names}
    factors = (
        "network_case",
        "topology",
        "installed_structure",
        "network_size",
        "operating_condition",
        "operating_input",
        "initial_fault",
        "episode",
        "source_group",
        "pf_input",
    )
    if group_key and group_key not in factors:
        factors += (group_key,)
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    independence = {}
    for factor in factors:
        groups = {
            name: {row.groups[factor] for row in rows if factor in row.groups}
            for name, rows in partitions.items()
        }
        shared = {f"{a}:{b}": len(groups[a] & groups[b]) for a, b in pairs}
        missing = {
            name: sum(factor not in row.groups for row in rows)
            for name, rows in partitions.items()
        }
        independence[factor] = {
            "unique": {name: len(keys) for name, keys in groups.items()},
            "missing": missing,
            "shared": shared,
            "isolated": not any(shared.values()) and not any(missing.values()),
        }

    def cutoff(row):
        return row.input_start if row.input_end is None else row.input_end

    windows = None
    if axis == "seconds":
        windows = {}
        for a, b in pairs:
            windows[f"{a}:{b}"] = {
                "input_or_target": _overlap(
                    [(r.input_start, r.target_end) for r in partitions[a]],
                    [(r.input_start, r.target_end) for r in partitions[b]],
                ),
                "input": _overlap(
                    [(r.input_start, cutoff(r)) for r in partitions[a]],
                    [(r.input_start, cutoff(r)) for r in partitions[b]],
                ),
                "target": _overlap(
                    [(cutoff(r), r.target_end) for r in partitions[a]],
                    [(cutoff(r), r.target_end) for r in partitions[b]],
                ),
                "earlier_targets_vs_later_inputs": _overlap(
                    [(cutoff(r), r.target_end) for r in partitions[a]],
                    [(r.input_start, cutoff(r)) for r in partitions[b]],
                ),
            }
    return {
        "strategy": split.strategy,
        "holdout_key": group_key
        if split.strategy == "group"
        else None
        if split.strategy in {"random", "temporal"}
        else split.strategy,
        "time_axis": axis,
        "window_overlap": windows,
        "factor_independence": independence,
        "partition_sizes": {key: len(rows) for key, rows in partitions.items()},
        "purged_samples": list(split.dropped),
    }

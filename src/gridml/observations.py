"""Causal, unit-specific PMU/SCADA feature slots for bus and branch measurements."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from pydantic import Field
from torch_geometric.data import HeteroData

from .domain import NonEmptyStr, Record, device_state

OBSERVATION_WIDTH = 7


class ObservationChannel(Record):
    level: Literal["bus", "branch"]
    variable: NonEmptyStr
    unit: NonEmptyStr
    source: NonEmptyStr
    max_age_s: float = Field(gt=0)
    lookback_s: float = Field(default=0, ge=0)
    minimum_coverage: float = Field(default=0, ge=0, le=1)


def latest_measurements(sample, observation, cutoff, allowed_sources):
    newest = {}
    for record in sample.measurements.records:
        if (record.variable, record.unit) != observation or record.time_s > cutoff:
            continue
        if allowed_sources is not None and record.source not in allowed_sources:
            continue
        rows = newest.get(record.device_id)
        if rows is None or rows[0].time_s < record.time_s:
            newest[record.device_id] = [record]
        elif rows[0].time_s == record.time_s and record not in rows:
            rows.append(record)
    ordered = {}
    for device, rows in newest.items():
        if len(rows) != 1:
            raise ValueError(f"ambiguous observation for {device} at {rows[0].time_s}")
        ordered[device] = rows[0]
    return ordered


def select_channels(sample, channels, cutoff, allowed_sources=None):
    data = []
    for channel in channels:
        when = cutoff - channel.lookback_s
        rows = latest_measurements(
            sample,
            (channel.variable, channel.unit),
            when,
            {channel.source}
            if allowed_sources is None
            else {channel.source} & allowed_sources,
        )
        data.append(
            (
                channel,
                {
                    key: row
                    for key, row in rows.items()
                    if when - row.time_s <= channel.max_age_s
                },
            )
        )
    return data


def observation_coverage(sample, channels, cutoff):
    inventory = {
        level: {
            d.id for d in devices if device_state(d, sample.condition.states).present
        }
        for level, devices in (
            ("bus", sample.case.buses),
            ("branch", sample.case.branches),
        )
    }
    report = []
    for channel, rows in select_channels(sample, channels, cutoff):
        devices = inventory[channel.level]
        valid = sum(
            key in devices and row.quality == "valid" for key, row in rows.items()
        )
        fraction = valid / len(devices) if devices else None
        report.append(
            {
                "channel": channel.model_dump(),
                "valid": valid,
                "expected": len(devices),
                "fraction": fraction,
                "meets_minimum": fraction is None
                or fraction >= channel.minimum_coverage,
            }
        )
    return report


def observation_values(row, cutoff):
    if row is None:
        return [0.0] * OBSERVATION_WIDTH
    valid = row.quality == "valid"
    uncertain = valid and row.uncertainty is not None
    return [
        row.value if valid else 0.0,
        float(valid),
        1.0,
        float(row.quality == "invalid"),
        cutoff - row.time_s,
        row.uncertainty if uncertain else 0.0,
        float(uncertain),
    ]


class MeasurementSlot(Record):
    tensors: tuple[str, ...]
    offset: int = Field(ge=0)
    width: Literal[2, 7]
    unit: NonEmptyStr


class MeasurementScale(MeasurementSlot):
    center: float
    scale: float = Field(gt=0)


def _feature_tensor(data, name):
    return data[name].x if isinstance(data, HeteroData) else getattr(data, name)


def _angle_period(unit):
    return {
        "rad": 2 * math.pi,
        "deg": 360.0,
        "degree": 360.0,
        "degrees": 360.0,
        "°": 360.0,
    }.get(unit.lower())


def _deviation(values, center, period):
    diff = values - center
    return (diff + period / 2).remainder(period) - period / 2 if period else diff


@dataclass(frozen=True)
class MeasurementStandardizer:
    scales: tuple[MeasurementScale, ...]

    @classmethod
    def fit(cls, graphs, slots):
        fitted = []
        for slot in slots:
            matrices = [
                _feature_tensor(graph.data, key)[
                    :, slot.offset : slot.offset + slot.width
                ]
                for graph in graphs
                for key in slot.tensors
            ]
            values = torch.cat([x[x[:, 1].bool(), 0].double() for x in matrices])
            if not torch.isfinite(values).all():
                raise ValueError("nonfinite valid measurement")
            period = _angle_period(slot.unit)
            if not values.numel():
                center, scale = 0.0, 1.0
            elif period:
                angle = values * (2 * math.pi / period)
                center = (
                    float(torch.atan2(angle.sin().mean(), angle.cos().mean()))
                    * period
                    / (2 * math.pi)
                )
                scale = float(_deviation(values, center, period).square().mean().sqrt())
            else:
                center, scale = float(values.mean()), float(values.std(unbiased=False))
            fitted.append(
                MeasurementScale(
                    **slot.model_dump(),
                    center=center,
                    scale=scale if scale > 1e-8 else 1.0,
                )
            )
        return cls(tuple(fitted))

    def apply(self, data):
        for spec in self.scales:
            for key in spec.tensors:
                slab = _feature_tensor(data, key)[
                    :, spec.offset : spec.offset + spec.width
                ]
                if slab.size(1) != spec.width:
                    raise ValueError(
                        "measurement preprocessing layout does not match the graph"
                    )
                valid = slab[:, 1].bool()
                delta = _deviation(
                    slab[:, 0].double(), spec.center, _angle_period(spec.unit)
                )
                slab[:, 0] = torch.where(valid, delta / spec.scale, 0.0)
                if spec.width == OBSERVATION_WIDTH:
                    slab[:, 5] = torch.where(
                        slab[:, 6].bool(), slab[:, 5] / spec.scale, 0.0
                    )

    def parameters(self):
        return [spec.model_dump(mode="json") for spec in self.scales]

    @classmethod
    def from_parameters(cls, values):
        return cls(tuple(MeasurementScale.model_validate(row) for row in values))

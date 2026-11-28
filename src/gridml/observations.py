"""Causal, unit-specific PMU/SCADA feature slots for bus and branch measurements."""

from typing import Literal

from pydantic import Field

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

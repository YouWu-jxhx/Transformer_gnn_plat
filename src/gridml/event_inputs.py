"""Index historical events against the same physical entities used by PyG batches."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, fields

import torch
from torch import Tensor

from .domain import EventRecord, GridCase

DEVICE_KINDS = ("bus", "branch", "transformer", "generator", "load", "shunt")
EVENT_KINDS = (
    "unknown",
    "branch_trip",
    "branch_close",
    "generator_trip",
    "load_shed",
    "protection",
    "bus_trip",
    "generator_start",
    "load_restore",
    "shunt_switch",
)
SOURCE_KINDS = (
    "unknown",
    "AFTER_INITIAL",
    "OL",
    "OFGS",
    "ULGT",
    "XL",
    "UFLS",
    "UVLS",
    "VC",
    "SH",
    "OPF",
    "ISLAND_DEENERGIZED",
)
PARAMETERS = ("load_before_mw", "load_after_mw", "load_mw", "generation", "local_depth")
DEVICE_FEATURE_WIDTH = 10
ALIASES = {"line_trip": "branch_trip", "gen_trip": "generator_trip"}
_EVENT_DEVICE = {
    "branch_trip": {"branch", "transformer"},
    "branch_close": {"branch", "transformer"},
    "bus_trip": {"bus"},
    "generator_trip": {"generator"},
    "generator_start": {"generator"},
    "load_shed": {"load"},
    "load_restore": {"load"},
    "shunt_switch": {"shunt"},
}


def event_kind_issue(event, device_kind):
    name = ALIASES.get(event.kind, event.kind)
    if name == "unknown" or name not in {*EVENT_KINDS, "external_disturbance"}:
        return f"unmapped_event_type:{event.kind}"
    if name in _EVENT_DEVICE and device_kind not in _EVENT_DEVICE[name]:
        return f"event_device_mismatch:{event.kind}"
    return None


@dataclass(frozen=True)
class EventDevice:
    kind: str
    nodes: tuple[int, ...]
    branch: int | None = None
    physical: tuple[float, ...] = (0.0,) * DEVICE_FEATURE_WIDTH


def event_devices(case: GridCase) -> dict[str, EventDevice]:
    nodes = {bus.id: i for i, bus in enumerate(case.buses)}
    devices = {key: EventDevice("bus", (index,)) for key, index in nodes.items()}
    devices.update(
        {
            edge.id: EventDevice(
                "branch" if edge.kind == "line" else "transformer",
                (nodes[edge.from_bus], nodes[edge.to_bus]),
                i,
            )
            for i, edge in enumerate(case.branches)
        }
    )
    for kind, rows in (
        ("generator", case.generators),
        ("load", case.loads),
        ("shunt", case.shunts),
    ):
        groups = defaultdict(list)
        for device in rows:
            groups[device.bus].append(device)
        fields = {
            "generator": ("pmin_mw", "pmax_mw", "qmin_mvar", "qmax_mvar"),
            "load": ("p_mw", "q_mvar"),
            "shunt": ("g_pu", "b_pu"),
        }[kind]
        for bus, appliances in groups.items():
            for index, item in enumerate(sorted(appliances, key=lambda row: row.id)):
                values = [getattr(item, key) for key in fields] + [None] * (
                    4 - len(fields)
                )
                scale = case.base_mva if kind in {"load", "generator"} else 1.0
                physical = (
                    index / len(appliances),
                    float(len(appliances)),
                    *(v / scale if v is not None else 0.0 for v in values),
                    *(float(v is not None) for v in values),
                )
                devices[item.id] = EventDevice(kind, (nodes[bus],), physical=physical)
    return devices


@dataclass(frozen=True)
class EventBatch:
    event_kind: Tensor
    device_kind: Tensor
    time_s: Tensor
    offset_s: Tensor
    frame_index: Tensor
    sample_index: Tensor
    node_events: Tensor
    branch_events: Tensor
    source_kind: Tensor
    parameters: Tensor
    parameter_mask: Tensor
    axis: Tensor
    device_features: Tensor
    records: tuple[tuple[EventRecord, ...], ...]

    @property
    def unmodeled_event_kinds(self):
        return tuple(
            sorted(
                {
                    event.kind
                    for rows in self.records
                    for event in rows
                    if ALIASES.get(event.kind, event.kind) not in EVENT_KINDS[1:]
                }
            )
        )

    def to(self, device):
        return EventBatch(
            *(getattr(self, field.name).to(device) for field in fields(self)[:-1]),
            records=self.records,
        )


def index_history_events(histories) -> EventBatch:
    types, devices, times, offsets, frames, samples = [], [], [], [], [], []
    node_events, branch_events, records = [], [], []
    sources, numeric, masks, axes, equipment = [], [], [], [], []
    node_offset = branch_offset = 0
    for sample, history in enumerate(histories):
        frame_times = history.order.input_times
        if (
            not frame_times
            or len(frame_times) != len(history.frames)
            or any(a >= b for a, b in zip(frame_times, frame_times[1:]))
        ):
            raise ValueError("history needs strictly increasing times for every frame")
        cutoff = frame_times[-1]
        records.append(history.events)
        for event in history.events:
            if not frame_times[0] <= event.time_s <= cutoff:
                raise ValueError("event lies outside observed history")
            if event.device_id not in history.devices:
                raise ValueError(
                    f"historical event references unmapped device {event.device_id}"
                )
            index = len(times)
            device = history.devices[event.device_id]
            name = ALIASES.get(event.kind, event.kind)
            issue = event_kind_issue(event, device.kind)
            if issue and issue.startswith("event_device_mismatch"):
                raise ValueError(f"{issue}: {event.device_id}")
            types.append(EVENT_KINDS.index(name) if name in EVENT_KINDS else 0)
            devices.append(DEVICE_KINDS.index(device.kind))
            equipment.append(device.physical)
            source = (event.source_kind or "").upper()
            sources.append(SOURCE_KINDS.index(source) if source in SOURCE_KINDS else 0)
            numeric.append([event.parameters.get(key, 0.0) for key in PARAMETERS])
            masks.append([key in event.parameters for key in PARAMETERS])
            axes.append(int(history.order.time_axis == "journal_step"))
            times.append(event.time_s)
            offsets.append(event.time_s - cutoff)
            frames.append(bisect_left(frame_times, event.time_s))
            samples.append(sample)
            node_events.extend((index, node_offset + node) for node in device.nodes)
            if device.branch is not None:
                branch_events.append((index, branch_offset + device.branch))
        node_offset += len(history.order.node_ids)
        branch_offset += len(history.order.edge_ids)
    return EventBatch(
        torch.tensor(types, dtype=torch.long),
        torch.tensor(devices, dtype=torch.long),
        torch.tensor(times, dtype=torch.float64),
        torch.tensor(offsets, dtype=torch.float32),
        torch.tensor(frames, dtype=torch.long),
        torch.tensor(samples, dtype=torch.long),
        torch.tensor(node_events, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        torch.tensor(branch_events, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        torch.tensor(sources, dtype=torch.long),
        torch.tensor(numeric, dtype=torch.float64).reshape(-1, len(PARAMETERS)),
        torch.tensor(masks, dtype=torch.bool).reshape(-1, len(PARAMETERS)),
        torch.tensor(axes, dtype=torch.long),
        torch.tensor(equipment, dtype=torch.float32).reshape(-1, DEVICE_FEATURE_WIDTH),
        tuple(records),
    )

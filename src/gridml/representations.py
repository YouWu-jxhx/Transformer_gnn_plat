"""PyG graph construction, masking, feature scaling and dynamic batch alignment."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch_geometric.data import Batch as PyGBatch
from torch_geometric.data import Data, HeteroData

from .contracts import EntityOrder
from .domain import BusInput, GridSnapshot, Sample, device_state

NODE_CONTINUOUS = 7
EDGE_CONTINUOUS = 5
NODE_DIM = NODE_CONTINUOUS * 2 + 6
EDGE_DIM = EDGE_CONTINUOUS * 2 + 3
GLOBAL_DIM = 2
OBS_DIM = 2
KINDS = ("PQ", "PV", "Slack", "Isolated")


@dataclass(frozen=True)
class Graph:
    data: Data
    order: EntityOrder


def _masked_columns(rows, columns):
    values = torch.tensor(
        [[0.0 if value is None else value for value in row] for row in rows],
        dtype=torch.float32,
    ).reshape(-1, columns)
    mask = torch.tensor(
        [[value is not None for value in row] for row in rows], dtype=torch.bool
    ).reshape(-1, columns)
    return values, mask


def _dispatch_by_bus(sample, states):
    """Derive an injection only when all enabled device contributions are known."""
    case, condition = sample.case, sample.condition
    terms = defaultdict(list)
    for load in case.loads:
        if device_state(load, states).in_service:
            point = condition.load.get(load.id, load)
            terms[load.bus].append((point.p_mw, point.q_mvar, -1))
    for gen in case.generators:
        if device_state(gen, states).in_service:
            point = condition.dispatch.get(gen.id)
            terms[gen.bus].append(
                (point.p_mw if point else None, point.q_mvar if point else None, 1)
            )
    computed = {}
    for bus in case.buses:
        explicit = condition.buses.get(bus.id, BusInput())
        columns = []
        for field, offset, allowed in (
            ("p_mw", 0, {"PQ", "PV"}),
            ("q_mvar", 1, {"PQ"}),
        ):
            value = getattr(explicit, field)
            rows = terms[bus.id]
            if (
                value is None
                and bus.kind in allowed
                and rows
                and all(row[offset] is not None for row in rows)
            ):
                value = sum(row[offset] * row[2] for row in rows)
            columns.append(value)
        computed[bus.id] = BusInput(
            p_mw=columns[0],
            q_mvar=columns[1],
            vm_set_pu=explicit.vm_set_pu,
            va_set_rad=explicit.va_set_rad,
        )
    return computed


def static_graph(
    sample: Sample,
    *,
    frame: GridSnapshot | None = None,
    observation: tuple[str, str] | None = None,
    cutoff: float | None = None,
    allowed_sources: frozenset[str] | None = None,
) -> Graph:
    case = sample.case
    if frame is not None and frame.time_s < sample.condition.time_s:
        raise ValueError("operating input follows the supplied historical frame")
    buses = {bus.id: i for i, bus in enumerate(case.buses)}
    states = sample.condition.states | (frame.states if frame else {})
    availability = [device_state(bus, states) for bus in case.buses]
    branch_availability = [device_state(branch, states) for branch in case.branches]
    rows = []
    categories = []
    # Derive exogenous setpoints from the input topology; historical frames may
    # expose their own solved states, but cannot retroactively change dispatch.
    dispatch = _dispatch_by_bus(sample, sample.condition.states)
    for bus, state in zip(case.buses, availability, strict=True):
        condition = dispatch[bus.id]
        solution = frame.buses.get(bus.id) if frame else None
        rows.append(
            [
                bus.base_kv,
                condition.p_mw / case.base_mva
                if condition and condition.p_mw is not None
                else None,
                condition.q_mvar / case.base_mva
                if condition and condition.q_mvar is not None
                else None,
                condition.vm_set_pu if condition else None,
                condition.va_set_rad if condition else None,
                solution.vm_pu if solution else None,
                solution.va_rad if solution else None,
            ]
        )
        kind = (
            solution.effective_kind
            if solution and solution.effective_kind
            else bus.kind
        )
        categories.append(
            [kind == k for k in KINDS] + [state.present, state.in_service]
        )
    node_values, node_mask = _masked_columns(rows, NODE_CONTINUOUS)
    node_present = torch.tensor(
        [state.present for state in availability], dtype=torch.bool
    )
    node_mask &= node_present[:, None]
    node_values.masked_fill_(~node_mask, 0)
    x = torch.cat((node_values, node_mask, torch.tensor(categories)), dim=1)
    edge_values, edge_mask = _masked_columns(
        [
            [edge.r_pu, edge.x_pu, edge.b_pu, edge.tap, edge.shift_rad]
            for edge in case.branches
        ],
        EDGE_CONTINUOUS,
    )
    edge_present = torch.tensor(
        [state.present for state in branch_availability], dtype=torch.bool
    )
    edge_mask &= edge_present[:, None]
    edge_values.masked_fill_(~edge_mask, 0)
    ends, arcs, arc_branch, signs, attributes = [], [], [], [], []
    for i, (branch, state) in enumerate(
        zip(case.branches, branch_availability, strict=True)
    ):
        left, right = buses[branch.from_bus], buses[branch.to_bus]
        online = state.in_service and all(
            availability[endpoint].in_service for endpoint in (left, right)
        )
        if state.in_service and not online:
            raise ValueError(f"active branch {branch.id} has unavailable terminal")
        ends.append((left, right))
        attributes.append((state.present, online, branch.kind == "transformer"))
        if online:
            arcs.extend(((left, right), (right, left)))
            arc_branch.extend((i, i))
            signs.extend((1.0, -1.0))
    branch_attr = torch.cat(
        (edge_values, edge_mask, torch.tensor(attributes).reshape(-1, 3)), dim=1
    )
    data = Data(
        x=x,
        edge_index=torch.tensor(arcs, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        branch_index=torch.tensor(ends, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        branch_attr=branch_attr,
        branch_present=edge_present,
        node_present=node_present,
        arc_branch_index=torch.tensor(arc_branch, dtype=torch.long),
        arc_direction=torch.tensor(signs, dtype=torch.float32)[:, None],
        u=torch.tensor(
            [[case.base_mva / 100.0, case.frequency_hz / 60.0]], dtype=torch.float32
        ),
    )
    if observation is not None:
        variable, unit = observation
        as_of = sample.condition.time_s if cutoff is None else cutoff
        recent = {}
        for measurement in sample.measurements.records:
            if (measurement.variable, measurement.unit) != (variable, unit):
                continue
            if measurement.time_s > as_of or (
                allowed_sources is not None
                and measurement.source not in allowed_sources
            ):
                continue
            previous = recent.get(measurement.device_id)
            if (
                previous
                and previous.time_s == measurement.time_s
                and previous != measurement
            ):
                raise ValueError(f"ambiguous observation for {measurement.device_id}")
            if previous is None or previous.time_s < measurement.time_s:
                recent[measurement.device_id] = measurement
        obs = [recent.get(bus.id) for bus in case.buses]
        values, mask = _masked_columns(
            [
                [m.value if m and m.quality == "valid" and state.present else None]
                for m, state in zip(obs, availability, strict=True)
            ],
            1,
        )
        data.x = torch.cat((x, values, mask), dim=1)
        data.obs_time_s = torch.tensor(
            [m.time_s if m else 0 for m in obs], dtype=torch.float64
        )
        data.obs_uncertainty, data.obs_uncertainty_mask = _masked_columns(
            [
                [
                    m.uncertainty
                    if m and m.quality == "valid" and state.present
                    else None
                ]
                for m, state in zip(obs, availability, strict=True)
            ],
            1,
        )
        data.obs_records = [m.model_dump(mode="json") if m else None for m in obs]
    graph = GridData(**data.to_dict())
    return Graph(
        graph, EntityOrder(sample.id, tuple(buses), tuple(b.id for b in case.branches))
    )


class GridData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "arc_branch_index":
            return self.branch_attr.size(0)
        return super().__inc__(key, value, *args, **kwargs)


def heterogeneous_graph(
    sample: Sample,
) -> tuple[HeteroData, dict[str, tuple[str, ...]]]:
    entry = static_graph(sample)
    graph = HeteroData()
    graph["bus"].x = entry.data.x
    graph["bus"].num_nodes = len(entry.order.node_ids)
    graph["bus"].present = entry.data.node_present
    graph.u = entry.data.u
    node_ids = {"bus": entry.order.node_ids}
    bus_index = {device_id: i for i, device_id in enumerate(entry.order.node_ids)}
    case = sample.case
    groups = {
        "branch": [b for b in case.branches if b.kind == "line"],
        "transformer": [b for b in case.branches if b.kind == "transformer"],
        "generator": case.generators,
        "load": case.loads,
        "shunt": case.shunts,
    }
    edge_index = {device_id: i for i, device_id in enumerate(entry.order.edge_ids)}
    for kind, devices in groups.items():
        node_ids[kind] = tuple(device.id for device in devices)
        states = [device_state(device, sample.condition.states) for device in devices]
        graph[kind].present = torch.tensor(
            [state.present for state in states], dtype=torch.bool
        )
        graph[kind].num_nodes = len(devices)
        if kind in {"branch", "transformer"}:
            graph[kind].x = entry.data.branch_attr[[edge_index[d.id] for d in devices]]
            relations = {
                "from_terminal": [d.from_bus for d in devices],
                "to_terminal": [d.to_bus for d in devices],
            }
        else:
            properties = {
                "generator": (
                    "pmin_mw",
                    "pmax_mw",
                    "qmin_mvar",
                    "qmax_mvar",
                    "renewable",
                ),
                "load": ("p_mw", "q_mvar"),
                "shunt": ("g_pu", "b_pu"),
            }
            values, mask = _masked_columns(
                [
                    [
                        getattr(device, attr) if state.present else None
                        for attr in properties[kind]
                    ]
                    for device, state in zip(devices, states, strict=True)
                ],
                len(properties[kind]),
            )
            online = torch.tensor(
                [state.in_service for state in states], dtype=torch.float32
            )
            graph[kind].x = torch.cat((values, mask, online[:, None]), dim=1)
            relations = {"connected_to": [d.bus for d in devices]}
        for relation, terminals in relations.items():
            pairs = [
                (i, bus_index[bus])
                for i, bus in enumerate(terminals)
                if states[i].present
            ]
            indexes = (
                torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()
            )
            graph[kind, relation, "bus"].edge_index = indexes
            graph["bus", f"rev_{relation}", kind].edge_index = indexes.flip(0)
    return graph, node_ids


@dataclass(frozen=True)
class History:
    frames: tuple[Graph, ...]
    order: EntityOrder
    events: tuple


def temporal_graph(sample: Sample, history: int) -> History:
    if sample.trajectory is None or not 0 < history <= len(sample.trajectory.frames):
        raise ValueError("insufficient past frames")
    frames = sample.trajectory.frames[:history]
    order = EntityOrder(
        sample.id,
        tuple(b.id for b in sample.case.buses),
        tuple(e.id for e in sample.case.branches),
        tuple(frame.time_s for frame in frames),
    )
    return History(
        tuple(static_graph(sample, frame=frame) for frame in frames),
        order,
        tuple(
            event
            for event in sample.trajectory.events
            if event.time_s <= frames[-1].time_s
        ),
    )


def batch_graphs(entries: Sequence[Graph]) -> PyGBatch:
    return PyGBatch.from_data_list(
        [entry.data for entry in entries], exclude_keys=["obs_records"]
    )


@dataclass(frozen=True)
class TemporalBatch:
    frames: tuple[PyGBatch, ...]
    elapsed_s: Tensor

    def to(self, device):
        return TemporalBatch(
            tuple(frame.to(device) for frame in self.frames), self.elapsed_s.to(device)
        )


def batch_histories(histories: Sequence[History]) -> TemporalBatch:
    width = len(histories[0].frames)
    if any(len(history.frames) != width for history in histories):
        raise ValueError("history lengths differ within a batch")
    frames = tuple(
        batch_graphs([history.frames[t] for history in histories]) for t in range(width)
    )
    times = [
        [point - h.order.input_times[0] for point in h.order.input_times]
        for h in histories
        for _ in h.order.edge_ids
    ]
    elapsed = torch.tensor(times, dtype=torch.float32).reshape(-1, width)
    return TemporalBatch(frames, elapsed)


@dataclass(frozen=True)
class Standardizer:
    node_center: Tensor
    node_scale: Tensor
    edge_center: Tensor
    edge_scale: Tensor

    @classmethod
    def fit(cls, training: Iterable[Graph]):
        graphs = list(training)
        if not graphs:
            raise ValueError("cannot fit without training graphs")

        def stats(name, dims):
            data = torch.cat([getattr(graph.data, name) for graph in graphs])
            values, mask = data[:, :dims].double(), data[:, dims : 2 * dims].bool()
            n = mask.sum(0).clamp(min=1)
            center = (values * mask).sum(0) / n
            variance = ((values - center).square() * mask).sum(0) / n
            std = variance.sqrt()
            return center.float(), torch.where(std > 1e-8, std, 1).float()

        return cls(*stats("x", NODE_CONTINUOUS), *stats("branch_attr", EDGE_CONTINUOUS))

    def transform(self, graph: Graph) -> Graph:
        data = graph.data.clone()
        for name, center, scale in (
            ("x", self.node_center, self.node_scale),
            ("branch_attr", self.edge_center, self.edge_scale),
        ):
            tensor = getattr(data, name)
            n = len(center)
            tensor[:, :n] = torch.where(
                tensor[:, n : 2 * n].bool(), (tensor[:, :n] - center) / scale, 0
            )
        return Graph(data, graph.order)

    def parameters(self) -> dict:
        return {key: value.tolist() for key, value in vars(self).items()}

    @classmethod
    def from_parameters(cls, values):
        stats = {}
        for field, width in (
            ("node_center", NODE_CONTINUOUS),
            ("node_scale", NODE_CONTINUOUS),
            ("edge_center", EDGE_CONTINUOUS),
            ("edge_scale", EDGE_CONTINUOUS),
        ):
            tensor = torch.tensor(values[field], dtype=torch.float32)
            if (
                tensor.shape != (width,)
                or not torch.isfinite(tensor).all()
                or (field.endswith("_scale") and (tensor <= 0).any())
            ):
                raise ValueError(f"invalid preprocessing field: {field}")
            stats[field] = tensor
        return cls(**stats)

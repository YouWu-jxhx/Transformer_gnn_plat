"""PyG graph construction, masking, feature scaling and dynamic batch alignment."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field

import torch
from torch import Tensor
from torch_geometric.data import Batch as PyGBatch
from torch_geometric.data import Data, HeteroData

from .contracts import EntityOrder
from .domain import EventRecord, GridSnapshot, Power, Sample, device_state
from .event_inputs import EventBatch, EventDevice, event_devices, index_history_events
from .observations import (
    OBSERVATION_WIDTH,
    MeasurementStandardizer,
    latest_measurements,
    observation_values,
    select_channels,
)
from .operating import resolve_operating
from .task_inputs import solved_bus_control, solved_shunt

NODE_CONTINUOUS = 7
EDGE_CONTINUOUS = 5
NODE_DIM = NODE_CONTINUOUS * 2 + 6
EDGE_DIM = EDGE_CONTINUOUS * 2 + 3
GLOBAL_DIM = 2
OBS_DIM = 2
DYNAMIC_NODE = 6
DYNAMIC_EDGE = 5
PHYSICAL_NODE_DIM = 20
PHYSICAL_EDGE_DIM = 2
POST_NODE_DIM = 8
KINDS = ("PQ", "PV", "Slack", "Isolated")
HETERO_TERMINALS = {
    "branch": ("from_terminal", "to_terminal"),
    "transformer": ("from_terminal", "to_terminal"),
    "generator": ("connected_to",),
    "load": ("connected_to",),
    "shunt": ("connected_to",),
}
HETERO_RELATIONS = tuple(
    edge
    for kind, relations in HETERO_TERMINALS.items()
    for relation in relations
    for edge in ((kind, relation, "bus"), ("bus", f"rev_{relation}", kind))
)
HETERO_FEATURES = {
    "branch": EDGE_DIM,
    "transformer": EDGE_DIM,
    "generator": 15,
    "load": 5,
    "shunt": 5,
}


@dataclass(frozen=True)
class Graph:
    data: Data | HeteroData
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


def recent_measurements(sample, observation, cutoff, allowed_sources):
    if observation is None:
        return {}
    as_of = sample.condition.time_s if cutoff is None else cutoff
    return latest_measurements(sample, observation, as_of, allowed_sources)


def static_graph(
    sample: Sample,
    *,
    frame: GridSnapshot | None = None,
    observation: tuple[str, str] | None = None,
    cutoff: float | None = None,
    allowed_sources: frozenset[str] | None = None,
    physical: bool = False,
    observation_channels=(),
    solved_input=False,
    legacy_post_controls=False,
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
    dispatch = resolve_operating(case, sample.condition).buses
    for bus, state in zip(case.buses, availability, strict=True):
        condition = dispatch[bus.id]
        usable_frame = frame is not None and (
            frame.stage is None
            or frame.stage == "pre_operating_point"
            or frame.converged is True
        )
        solution = (
            frame.buses.get(bus.id)
            if usable_frame
            and state.in_service
            and (frame.observed_devices is None or bus.id in frame.observed_devices)
            else None
        )
        injection = solution if solved_input else condition
        control = (
            solved_bus_control(frame, bus)
            if solved_input and frame is not None and not legacy_post_controls
            else condition
        )
        rows.append(
            [
                bus.base_kv,
                injection.p_mw / case.base_mva
                if injection and injection.p_mw is not None
                else None,
                injection.q_mvar / case.base_mva
                if injection and injection.q_mvar is not None
                else None,
                control.vm_set_pu if control else None,
                control.va_set_rad if control else None,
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
        recent = recent_measurements(sample, observation, cutoff, allowed_sources)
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
    ratings, known = _masked_columns(
        [
            [
                edge.rate_mva / case.base_mva
                if edge.rate_mva is not None and state.present
                else None
            ]
            for edge, state in zip(case.branches, branch_availability, strict=True)
        ],
        1,
    )
    data.rate_pu, data.rate_known = ratings[:, 0], known[:, 0]
    if physical:
        data.branch_attr = torch.cat((data.branch_attr, ratings, known), dim=1)
        _physical_features(
            data, sample, states, frame, solved_input and not legacy_post_controls
        )
    if solved_input:
        if frame is None or frame.converged is not True:
            raise ValueError("solved input requires a converged observed frame")
        by_bus = defaultdict(lambda: [0.0] * 4)
        for devices, points, offset in (
            (case.loads, frame.loads, 0),
            (case.generators, frame.generators, 2),
        ):
            for device in devices:
                if device_state(device, states).in_service:
                    point = points[device.id]
                    by_bus[device.bus][offset] += point.p_mw / case.base_mva
                    by_bus[device.bus][offset + 1] += point.q_mvar / case.base_mva
        values, mask = _masked_columns(
            [
                by_bus[bus.id] if state.in_service else [None] * 4
                for bus, state in zip(case.buses, availability, strict=True)
            ],
            4,
        )
        data.x = torch.cat((data.x, values, mask), dim=1)
    if observation_channels:
        if cutoff is None:
            raise ValueError("measurement channels require a physical cutoff")
        observations = select_channels(
            sample, observation_channels, cutoff, allowed_sources
        )
        for level, inventory, availability, attribute in (
            ("bus", case.buses, availability, "x"),
            ("branch", case.branches, branch_availability, "branch_attr"),
        ):
            slots = [rows for channel, rows in observations if channel.level == level]
            if slots:
                values = [
                    [
                        value
                        for rows in slots
                        for value in observation_values(
                            rows.get(item.id) if state.present else None, cutoff
                        )
                    ]
                    for item, state in zip(inventory, availability, strict=True)
                ]
                encoded = torch.tensor(values, dtype=torch.float32).reshape(
                    -1, len(slots) * OBSERVATION_WIDTH
                )
                setattr(
                    data,
                    attribute,
                    torch.cat((getattr(data, attribute), encoded), dim=1),
                )
    graph = GridData(**data.to_dict())
    return Graph(
        graph, EntityOrder(sample.id, tuple(buses), tuple(b.id for b in case.branches))
    )


def _physical_features(data, sample, states, frame, strict_shunts=False):
    case = sample.case
    generators, shunts = defaultdict(list), defaultdict(list)
    for d in case.generators:
        generators[d.bus].append(d)
    for s in case.shunts:
        if device_state(s, states).in_service:
            if strict_shunts:
                value = solved_shunt(frame, s) if frame is not None else None
                if value is None:
                    raise ValueError(
                        f"missing shunt admittance for solved input: {s.id}"
                    )
            else:
                value = frame.shunt_admittances.get(s.id, s) if frame else s
            shunts[s.bus].append(value)

    def aggregate(devices, name):
        values = [getattr(d, name) for d in devices]
        return (
            sum(values) / case.base_mva if all(v is not None for v in values) else None
        )

    nodes = []
    for bus in case.buses:
        all_gen = generators[bus.id]
        online = [d for d in all_gen if device_state(d, states).in_service]
        v = (
            bus.vmin_pu,
            bus.vmax_pu,
            sum(s.g_pu for s in shunts[bus.id]),
            sum(s.b_pu for s in shunts[bus.id]),
            *(
                aggregate(online, key)
                for key in ("pmin_mw", "pmax_mw", "qmin_mvar", "qmax_mvar")
            ),
            len(online),
            sum(device_state(d, states).present for d in all_gen),
        )
        nodes.append(v if device_state(bus, states).present else [None] * 10)
    values, mask = _masked_columns(nodes, 10)
    data.x = torch.cat((data.x, values, mask), dim=1)


class GridData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "arc_branch_index":
            return self.branch_attr.size(0)
        return super().__inc__(key, value, *args, **kwargs)


def heterogeneous_graph(
    sample: Sample,
    *,
    frame: GridSnapshot | None = None,
    observation: tuple[str, str] | None = None,
    cutoff: float | None = None,
    allowed_sources: frozenset[str] | None = None,
    physical: bool = False,
    observation_channels=(),
    solved_input=False,
    legacy_post_controls=False,
) -> tuple[HeteroData, dict[str, tuple[str, ...]]]:
    entry = static_graph(
        sample,
        frame=frame,
        observation=observation,
        cutoff=cutoff,
        allowed_sources=allowed_sources,
        physical=physical,
        observation_channels=observation_channels,
        solved_input=solved_input,
        legacy_post_controls=legacy_post_controls,
    )
    graph = HeteroData()
    graph["bus"].x = entry.data.x
    graph["bus"].num_nodes = len(entry.order.node_ids)
    graph["bus"].present = graph.node_present = entry.data.node_present
    graph.branch_present = entry.data.branch_present
    graph.u = entry.data.u
    graph.rate_pu = entry.data.rate_pu
    graph.rate_known = entry.data.rate_known
    ids = {"bus": entry.order.node_ids, "physical_branch": entry.order.edge_ids}
    bus_index = {key: i for i, key in enumerate(entry.order.node_ids)}
    case, condition = sample.case, sample.condition
    merged_states = condition.states | (frame.states if frame else {})
    online_bus = {
        bus.id for bus in case.buses if device_state(bus, merged_states).in_service
    }
    usable_frame = frame and (
        frame.stage is None
        or frame.stage == "pre_operating_point"
        or frame.converged is True
    )
    recent = recent_measurements(sample, observation, cutoff, allowed_sources)
    devices_by_type = {
        "branch": [b for b in case.branches if b.kind == "line"],
        "transformer": [b for b in case.branches if b.kind == "transformer"],
        "generator": case.generators,
        "load": case.loads,
        "shunt": case.shunts,
    }
    edge_index = {key: i for i, key in enumerate(entry.order.edge_ids)}

    def pu(value):
        return value / case.base_mva if value is not None else None

    def generator_voltage(gen):
        if solved_input and not legacy_post_controls:
            value = frame.generator_voltage_setpoints.get(gen.id)
            return value if value is not None and value > 0 else None
        return condition.generator_voltage_setpoints.get(gen.id, gen.vm_set_pu)

    def features(kind, device):
        if kind == "generator":
            point = (
                frame.generators.get(device.id)
                if usable_frame
                else condition.dispatch.get(device.id)
            )
            return [
                pu(device.pmin_mw),
                pu(device.pmax_mw),
                pu(device.qmin_mvar),
                pu(device.qmax_mvar),
                device.renewable,
                pu(point.p_mw) if point else None,
                pu(point.q_mvar) if point else None,
            ]
        if kind == "load":
            point = (
                frame.loads.get(device.id)
                if usable_frame
                else condition.load.get(device.id, device)
            )
            return [pu(point.p_mw), pu(point.q_mvar)] if point else [None, None]
        if solved_input and not legacy_post_controls:
            admittance = solved_shunt(frame, device)
        else:
            admittance = (
                frame.shunt_admittances.get(device.id, device) if frame else device
            )
        return [admittance.g_pu, admittance.b_pu] if admittance else [None, None]

    for kind, devices in devices_by_type.items():
        ids[kind] = tuple(device.id for device in devices)
        states = [device_state(device, merged_states) for device in devices]
        graph[kind].present = torch.tensor(
            [s.present for s in states], dtype=torch.bool
        )
        graph[kind].num_nodes = len(devices)
        if kind in {"branch", "transformer"}:
            order = torch.tensor([edge_index[d.id] for d in devices], dtype=torch.long)
            graph[kind].x = entry.data.branch_attr[order]
            graph[kind].canonical_position = order
            terminals = ([d.from_bus for d in devices], [d.to_bus for d in devices])
        else:
            width = (HETERO_FEATURES[kind] - 1) // 2
            values, mask = _masked_columns(
                [
                    features(kind, device) if state.present else [None] * width
                    for device, state in zip(devices, states, strict=True)
                ],
                width,
            )
            active = torch.tensor([s.in_service for s in states], dtype=torch.float32)
            graph[kind].x = torch.cat((values, mask, active[:, None]), dim=1)
            if physical and kind == "generator":
                gp, valid = _masked_columns(
                    [
                        [generator_voltage(d) if state.in_service else None]
                        for d, state in zip(devices, states, strict=True)
                    ],
                    1,
                )
                graph[kind].x = torch.cat((graph[kind].x, gp, valid), dim=1)
            terminals = ([d.bus for d in devices],)
        if observation is not None:
            rows = [recent.get(d.id) for d in devices]
            values, mask = _masked_columns(
                [
                    [m.value if m and m.quality == "valid" and state.present else None]
                    for m, state in zip(rows, states, strict=True)
                ],
                1,
            )
            graph[kind].x = torch.cat((graph[kind].x, values, mask), dim=1)
            graph[kind].obs_time_s = torch.tensor(
                [m.time_s if m else 0 for m in rows], dtype=torch.float64
            )
        for relation, connected in zip(HETERO_TERMINALS[kind], terminals, strict=True):
            pairs = [
                (i, bus_index[bus])
                for i, bus in enumerate(connected)
                if states[i].in_service and bus in online_bus
            ]
            indexes = (
                torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()
            )
            graph[kind, relation, "bus"].edge_index = indexes
            graph["bus", f"rev_{relation}", kind].edge_index = indexes.flip(0)
    return graph, ids


@dataclass(frozen=True)
class History:
    frames: tuple[Graph, ...]
    order: EntityOrder
    events: tuple[EventRecord, ...]
    devices: dict[str, EventDevice] = dc_field(default_factory=dict)


def temporal_graph(
    sample: Sample, history: int, *, start=0, dynamic=False, ratings=False, cache=None
) -> History:
    if (
        sample.trajectory is None
        or history < 1
        or start < 0
        or start + history > len(sample.trajectory.frames)
    ):
        raise ValueError("insufficient past frames")
    frames = sample.trajectory.frames[start : start + history]
    graphs = []
    for index, frame in enumerate(frames, start):
        graph = cache.get(index) if cache is not None else None
        if graph is None:
            graph = static_graph(sample, frame=frame)
            if dynamic:
                _add_dynamic_features(graph.data, sample, frame)
            if ratings:
                values = graph.data.rate_pu[:, None]
                known = graph.data.rate_known[:, None]
                graph.data.branch_attr = torch.cat(
                    (graph.data.branch_attr, values, known), dim=1
                )
            if cache is not None:
                cache[index] = graph
        graphs.append(graph)
    order = EntityOrder(
        sample.id,
        tuple(b.id for b in sample.case.buses),
        tuple(e.id for e in sample.case.branches),
        tuple(frame.time_s for frame in frames),
        time_axis=sample.trajectory.time_axis,
        episode_id=sample.trajectory.id,
        window_start=start,
    )
    return History(
        tuple(graphs),
        order,
        tuple(
            event
            for event in sample.trajectory.events
            if frames[0].time_s <= event.time_s <= frames[-1].time_s
        ),
        event_devices(sample.case),
    )


def _add_dynamic_features(data, sample, frame):
    case = sample.case
    states = sample.condition.states | frame.states
    observed = (
        set(frame.observed_devices) if frame.observed_devices is not None else None
    )
    solved = (
        frame.stage is None
        or frame.stage == "pre_operating_point"
        or frame.converged is True
    )
    loads, generators = defaultdict(list), defaultdict(list)

    def collect(items, current, baseline, result):
        for device in items:
            was_online = device_state(device, sample.condition.states).in_service
            now_online = device_state(device, states).in_service
            if not (was_online or now_online):
                continue
            before = (
                baseline.get(device.id, device)
                if was_online
                else Power(p_mw=0, q_mvar=0)
            )
            after = current.get(device.id) if now_online else Power(p_mw=0, q_mvar=0)
            result[device.bus].append(
                tuple(
                    a - b if a is not None and b is not None else None
                    for a, b in zip(
                        (after.p_mw, after.q_mvar) if after else (None, None),
                        (
                            getattr(before, "p_mw", None),
                            getattr(before, "q_mvar", None),
                        ),
                        strict=True,
                    )
                )
            )

    collect(case.loads, frame.loads, sample.condition.load, loads)
    collect(case.generators, frame.generators, sample.condition.dispatch, generators)

    def totals(rows):
        return (
            tuple(
                sum(channel) if all(x is not None for x in channel) else None
                for channel in zip(*rows, strict=True)
            )
            if rows
            else (None, None)
        )

    def known(device):
        return device_state(device, states).in_service and (
            observed is None or device.id in observed
        )

    def powered(value):
        return value / case.base_mva if value is not None else None

    nodes, branches = [], []
    for bus in case.buses:
        state = frame.buses.get(bus.id) if solved else None
        values = (state.p_mw, state.q_mvar) if state else (None, None)
        node = (*values, *totals(loads[bus.id]), *totals(generators[bus.id]))
        # Loads are recorded input even before a solve. PG/QG and branch flows require a usable solve.
        if not solved:
            node = (*node[:4], None, None)
        nodes.append(
            [powered(v) for v in node] if known(bus) else [None] * DYNAMIC_NODE
        )
    for branch in case.branches:
        flow = frame.branches.get(branch.id) if solved and known(branch) else None
        branches.append(
            [
                powered(flow.from_end.p_mw),
                powered(flow.from_end.q_mvar),
                powered(flow.to_end.p_mw),
                powered(flow.to_end.q_mvar),
                flow.loading_fraction,
            ]
            if flow
            else [None] * DYNAMIC_EDGE
        )
    x, xm = _masked_columns(nodes, DYNAMIC_NODE)
    e, em = _masked_columns(branches, DYNAMIC_EDGE)
    data.x = torch.cat((data.x, x, xm), dim=1)
    data.branch_attr = torch.cat((data.branch_attr, e, em), dim=1)


def batch_graphs(entries: Sequence[Graph]) -> PyGBatch:
    return PyGBatch.from_data_list(
        [entry.data for entry in entries], exclude_keys=["obs_records"]
    )


@dataclass(frozen=True)
class TemporalBatch:
    frames: tuple[PyGBatch, ...]
    elapsed_s: Tensor
    events: EventBatch | None = None

    def to(self, device):
        return TemporalBatch(
            tuple(frame.to(device) for frame in self.frames),
            self.elapsed_s.to(device),
            self.events.to(device) if self.events is not None else None,
        )


def batch_histories(
    histories: Sequence[History], *, include_events=True
) -> TemporalBatch:
    if not histories:
        raise ValueError("expected at least one history")
    if len({history.order.time_axis for history in histories}) != 1:
        raise ValueError("history time axes differ within a batch")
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
    events = index_history_events(histories) if include_events else None
    return TemporalBatch(frames, elapsed, events)


@dataclass(frozen=True)
class Standardizer:
    node_center: Tensor
    node_scale: Tensor
    edge_center: Tensor
    edge_scale: Tensor
    dynamic_node_center: Tensor | None = None
    dynamic_node_scale: Tensor | None = None
    dynamic_edge_center: Tensor | None = None
    dynamic_edge_scale: Tensor | None = None
    measurements: MeasurementStandardizer | None = None

    @classmethod
    def fit(cls, training: Iterable[Graph], *, measurement_slots=()):
        graphs = list(training)
        if not graphs:
            raise ValueError("cannot fit without training graphs")

        def stats(columns, dims):
            data = torch.cat(columns)
            values, mask = data[:, :dims].double(), data[:, dims : 2 * dims].bool()
            n = mask.sum(0).clamp(min=1)
            center = (values * mask).sum(0) / n
            variance = ((values - center).square() * mask).sum(0) / n
            std = variance.sqrt()
            return center.float(), torch.where(std > 1e-8, std, 1).float()

        nodes, branches = [], []
        for graph in graphs:
            data = graph.data
            if isinstance(data, HeteroData):
                nodes.append(data["bus"].x)
                branches.extend(data[kind].x for kind in ("branch", "transformer"))
            else:
                nodes.append(data.x)
                branches.append(data.branch_attr)
        dynamic = ()
        if nodes[0].size(1) == NODE_DIM + DYNAMIC_NODE * 2:
            dynamic = (
                *stats([x[:, NODE_DIM:] for x in nodes], DYNAMIC_NODE),
                *stats([x[:, EDGE_DIM:] for x in branches], DYNAMIC_EDGE),
            )
        return cls(
            *stats([x[:, :NODE_DIM] for x in nodes], NODE_CONTINUOUS),
            *stats([x[:, :EDGE_DIM] for x in branches], EDGE_CONTINUOUS),
            *dynamic,
            measurements=MeasurementStandardizer.fit(graphs, measurement_slots)
            if measurement_slots
            else None,
        )

    def transform(self, graph: Graph) -> Graph:
        data = graph.data.clone()
        if isinstance(data, HeteroData):
            nodes = (data["bus"].x,)
            edges = (data["branch"].x, data["transformer"].x)
        else:
            nodes, edges = (data.x,), (data.branch_attr,)
        for tensor, center, scale in (
            *((x, self.node_center, self.node_scale) for x in nodes),
            *((x, self.edge_center, self.edge_scale) for x in edges),
        ):
            n = len(center)
            tensor[:, :n] = torch.where(
                tensor[:, n : 2 * n].bool(), (tensor[:, :n] - center) / scale, 0
            )
        if self.dynamic_node_center is not None:
            for tensor, offset, center, scale in (
                (data.x, NODE_DIM, self.dynamic_node_center, self.dynamic_node_scale),
                (
                    data.branch_attr,
                    EDGE_DIM,
                    self.dynamic_edge_center,
                    self.dynamic_edge_scale,
                ),
            ):
                n = len(center)
                values, mask = (
                    tensor[:, offset : offset + n],
                    tensor[:, offset + n : offset + 2 * n],
                )
                values.copy_(torch.where(mask.bool(), (values - center) / scale, 0))
        if self.measurements is not None:
            self.measurements.apply(data)
        return Graph(data, graph.order)

    def parameters(self) -> dict:
        return {
            key: value.parameters() if key == "measurements" else value.tolist()
            for key, value in vars(self).items()
            if value is not None
        }

    @classmethod
    def from_parameters(cls, values):
        stats = {}
        dynamic = (
            "dynamic_node_center",
            "dynamic_node_scale",
            "dynamic_edge_center",
            "dynamic_edge_scale",
        )
        enabled = any(key in values for key in dynamic)
        if enabled and not all(key in values for key in dynamic):
            raise ValueError("incomplete dynamic preprocessing")
        for field, width in (
            *(
                tuple(
                    zip(
                        dynamic,
                        (DYNAMIC_NODE, DYNAMIC_NODE, DYNAMIC_EDGE, DYNAMIC_EDGE),
                        strict=True,
                    )
                )
                if enabled
                else ()
            ),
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
        if "measurements" in values:
            stats["measurements"] = MeasurementStandardizer.from_parameters(
                values["measurements"]
            )
        return cls(**stats)

"""Reusable optional graph baselines and entity-level decoders."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch_geometric.nn import (
    GINEConv,
    HeteroConv,
    SAGEConv,
    TransformerConv,
    global_mean_pool,
)
from torch_geometric.utils import to_dense_batch

from .event_inputs import (
    DEVICE_FEATURE_WIDTH,
    DEVICE_KINDS,
    EVENT_KINDS,
    PARAMETERS,
    SOURCE_KINDS,
    EventBatch,
)
from .representations import (
    HETERO_FEATURES,
    HETERO_RELATIONS,
    NODE_DIM,
    OBS_DIM,
    TemporalBatch,
)


class SpatialEncoder(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden, kind, heads=4):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Linear(node_dim, hidden)
        if kind == "graphsage":
            self.spatial = SAGEConv(hidden, hidden)
        elif kind == "edge_gnn":
            self.spatial = GINEConv(
                nn.Sequential(
                    nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden)
                ),
                edge_dim=edge_dim + 1,
            )
        elif kind == "transformer":
            if hidden % heads:
                raise ValueError("hidden size must be divisible by attention heads")
            self.spatial = TransformerConv(
                hidden, hidden // heads, heads=heads, edge_dim=edge_dim + 1
            )
            self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
        elif kind == "mlp":
            self.spatial = nn.Linear(hidden, hidden)
        else:
            raise ValueError(f"unknown spatial model {kind}")
        self.norm = nn.LayerNorm(hidden)
        self.output = nn.GELU()

    def forward(self, graph):
        x = torch.nn.functional.gelu(self.encoder(graph.x))
        if self.kind == "graphsage":
            x = x + self.spatial(x, graph.edge_index)
        elif self.kind in {"edge_gnn", "transformer"}:
            arc = torch.cat(
                (graph.branch_attr[graph.arc_branch_index], graph.arc_direction), dim=1
            )
            x = x + self.spatial(x, graph.edge_index, arc)
        else:
            x = x + self.spatial(x)
        if self.kind == "transformer":
            dense, mask = to_dense_batch(x, graph.batch, batch_size=graph.num_graphs)
            present, _ = to_dense_batch(
                graph.node_present, graph.batch, batch_size=graph.num_graphs
            )
            active = mask & present
            # A fully absent graph receives a dummy key, and its outputs are masked below.
            active[:, 0] |= ~active.any(dim=1)
            attention, _ = self.attention(
                dense, dense, dense, key_padding_mask=~active, need_weights=False
            )
            x = x + attention[mask]
        return self.output(self.norm(x)) * graph.node_present[:, None]


class EntityDecoder(nn.Module):
    def __init__(self, input_dim, hidden, channels):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(input_dim, hidden), nn.GELU())
        self.readout = nn.Linear(hidden, channels)

    def forward(self, x):
        return self.readout(self.embedding(x))


class StaticModel(nn.Module):
    def __init__(
        self,
        node_dim,
        edge_dim,
        global_dim,
        hidden,
        fields: Mapping[str, tuple[str, int]],
        *,
        kind="graphsage",
        heads=4,
    ):
        super().__init__()
        self.fields = dict(fields)
        self.spatial = SpatialEncoder(node_dim, edge_dim, hidden, kind, heads)
        widths = {
            "node": hidden,
            "edge": hidden * 2 + edge_dim,
            "graph": hidden + global_dim,
        }
        self.decoders = nn.ModuleDict(
            {
                name: EntityDecoder(widths[level], hidden, channels)
                for name, (level, channels) in fields.items()
            }
        )

    def forward(self, graph):
        nodes = self.spatial(graph)
        left, right = graph.branch_index
        edge = torch.cat((nodes[left], nodes[right], graph.branch_attr), dim=1)
        pooled = global_mean_pool(nodes, graph.batch, size=graph.num_graphs)
        counts = global_mean_pool(
            graph.node_present.float(), graph.batch, size=graph.num_graphs
        )
        pooled = pooled / counts.clamp(min=1e-8)[:, None]
        features = {
            "node": nodes,
            "edge": edge,
            "graph": torch.cat((pooled, graph.u), dim=1),
        }
        return {
            key: decoder(features[self.fields[key][0]])
            for key, decoder in self.decoders.items()
        }


class TemporalGraphModel(nn.Module):
    """Spatial encoding per frame and a GRU over aligned physical branches."""

    def __init__(
        self, node_dim, edge_dim, hidden, horizon, *, spatial_kind="graphsage", heads=4
    ):
        super().__init__()
        self.spatial = SpatialEncoder(node_dim, edge_dim, hidden, spatial_kind, heads)
        self.edge_embedding = nn.Linear(hidden * 2 + edge_dim + 1, hidden)
        self.temporal = nn.GRUCell(hidden, hidden)
        self.decoder = EntityDecoder(hidden, hidden, horizon)

    def event_context(self, batch: TemporalBatch) -> tuple[Tensor, ...] | None:
        return None

    def forward(self, batch: TemporalBatch) -> dict[str, Tensor]:
        context = self.event_context(batch)
        state = batch.elapsed_s.new_zeros(
            (batch.elapsed_s.size(0), self.temporal.hidden_size)
        )
        for t, graph in enumerate(batch.frames):
            encoded = self.spatial(graph)
            left, right = graph.branch_index
            timing = torch.log1p(batch.elapsed_s[:, t : t + 1])
            features = (encoded[left], encoded[right], graph.branch_attr, timing)
            if context is not None:
                features += (context[t],)
            embedded = self.edge_embedding(torch.cat(features, dim=1))
            state = torch.where(
                graph.branch_present[:, None], self.temporal(embedded, state), state
            )
        return {"events": self.decoder(state)}


class EventEncoder(nn.Module):
    """Encode typed historical events and preserve one row per source record."""

    def __init__(self, hidden: int, *, extended=True, device_features=False):
        super().__init__()
        self.extended = extended
        self.kind = nn.Embedding(len(EVENT_KINDS), hidden)
        self.device = nn.Embedding(len(DEVICE_KINDS), hidden)
        self.time = nn.Linear(1, hidden)
        if extended:
            self.source = nn.Embedding(len(SOURCE_KINDS), hidden)
            self.axis = nn.Embedding(2, hidden)
            self.position = nn.Linear(1, hidden)
            self.numeric = nn.Linear(2 * len(PARAMETERS), hidden)
        self.physical = (
            nn.Linear(DEVICE_FEATURE_WIDTH, hidden, bias=False)
            if device_features
            else None
        )
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.GELU())

    def forward(self, events: EventBatch) -> Tensor:
        age = torch.log1p(-events.offset_s)[:, None]
        features = (
            self.kind(events.event_kind)
            + self.device(events.device_kind)
            + self.time(age)
        )
        if self.extended:
            values = (
                events.parameters.sign() * torch.log1p(events.parameters.abs())
            ).to(age.dtype)
            params = torch.cat(
                (values * events.parameter_mask, events.parameter_mask.to(age.dtype)),
                dim=1,
            )
            position = torch.log1p(events.frame_index.to(age.dtype))[:, None]
            features = (
                features
                + self.source(events.source_kind)
                + self.axis(events.axis)
                + self.position(position)
                + self.numeric(params)
            )
        if self.physical is not None:
            features = features + self.physical(events.device_features)
        return self.output(features)


class EventTemporalModel(TemporalGraphModel):
    """Fuse event effects on from-bus, to-bus and direct branch with a frame GRU."""

    def __init__(
        self,
        node_dim,
        edge_dim,
        hidden,
        horizon,
        *,
        extended=True,
        spatial_kind="graphsage",
        heads=4,
        device_features=False,
    ):
        super().__init__(
            node_dim, edge_dim, hidden, horizon, spatial_kind=spatial_kind, heads=heads
        )
        self.event_encoder = EventEncoder(
            hidden, extended=extended, device_features=device_features
        )
        self.edge_embedding = nn.Linear(hidden * 5 + edge_dim + 1, hidden)

    def event_context(self, batch: TemporalBatch) -> tuple[Tensor, ...]:
        events = batch.events
        if events is None:
            raise ValueError("event_temporal requires indexed historical events")
        encoded = self.event_encoder(events)

        def aggregate(mapping, count, frame):
            event_ids, entities = mapping
            at_frame = events.frame_index[event_ids] == frame
            return encoded.new_zeros((count, encoded.size(1))).index_add(
                0,
                entities[at_frame],
                encoded[event_ids[at_frame]],
            )

        context = []
        for t, graph in enumerate(batch.frames):
            left, right = graph.branch_index
            nodes = aggregate(events.node_events, graph.num_nodes, t)
            branches = aggregate(events.branch_events, graph.branch_attr.size(0), t)
            context.append(torch.cat((nodes[left], nodes[right], branches), dim=1))
        return tuple(context)


class HeterogeneousModel(nn.Module):
    """Typed equipment messages with canonical-order bus and physical-branch heads."""

    def __init__(
        self,
        node_dim,
        edge_dim,
        global_dim,
        hidden,
        fields,
        *,
        heads=4,
        physical=False,
        observation_width=None,
    ):
        super().__init__()
        extra = (
            (OBS_DIM if node_dim > NODE_DIM else 0)
            if observation_width is None
            else observation_width
        )
        if physical and observation_width is None:
            extra = 0
        dimensions = {
            "bus": node_dim,
            **{
                kind: (
                    edge_dim
                    if kind in {"branch", "transformer"}
                    else width + (2 if physical and kind == "generator" else 0)
                )
                + extra
                for kind, width in HETERO_FEATURES.items()
            },
        }
        self.encoders = nn.ModuleDict(
            {kind: nn.Linear(width, hidden) for kind, width in dimensions.items()}
        )
        self.layers = nn.ModuleList(
            [
                HeteroConv(
                    {
                        relation: SAGEConv(
                            (hidden, hidden), hidden, root_weight=False, bias=False
                        )
                        for relation in HETERO_RELATIONS
                    },
                    aggr="sum",
                )
                for _ in range(2)
            ]
        )
        self.fields = dict(fields)
        self.decoders = nn.ModuleDict(
            {
                name: EntityDecoder(
                    hidden + (global_dim if level == "graph" else 0), hidden, channels
                )
                for name, (level, channels) in fields.items()
            }
        )

    def forward(self, graph):
        states = {
            kind: torch.nn.functional.gelu(encode(graph[kind].x))
            * graph[kind].present[:, None]
            for kind, encode in self.encoders.items()
        }
        for layer in self.layers:
            messages = layer(states, graph.edge_index_dict)
            states = {
                kind: torch.nn.functional.gelu(state + messages[kind])
                * graph[kind].present[:, None]
                for kind, state in states.items()
            }
        line, transformer = graph["branch"], graph["transformer"]
        counts = line.ptr.diff() + transformer.ptr.diff()
        starts = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
        physical = torch.cat(
            [
                starts[part.batch] + part.canonical_position
                for part in (line, transformer)
            ]
        )
        edges = torch.cat((states["branch"], states["transformer"]))[physical.argsort()]
        nodes, bus_batch = states["bus"], graph["bus"].batch
        pooled = global_mean_pool(nodes, bus_batch, size=graph.num_graphs)
        active = global_mean_pool(
            graph["bus"].present.float(), bus_batch, size=graph.num_graphs
        )
        pooled = pooled / active.clamp(min=1e-8)[:, None]
        features = {
            "node": nodes,
            "edge": edges,
            "generator": states["generator"],
            "graph": torch.cat((pooled, graph.u), dim=1),
        }
        return {
            key: decoder(features[self.fields[key][0]])
            for key, decoder in self.decoders.items()
        }


MODELS = {
    "mlp": lambda **options: StaticModel(kind="mlp", **options),
    "graphsage": lambda **options: StaticModel(kind="graphsage", **options),
    "transformer": lambda **options: StaticModel(kind="transformer", **options),
    "temporal": TemporalGraphModel,
    "edge_gnn": lambda **options: StaticModel(kind="edge_gnn", **options),
    "event_temporal": EventTemporalModel,
    "hetero": HeterogeneousModel,
}


def build_model(name, **options):
    if name not in MODELS:
        raise ValueError(f"unknown model: {name}")
    return MODELS[name](**options)

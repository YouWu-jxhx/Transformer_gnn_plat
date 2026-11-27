"""Reusable optional graph baselines and entity-level decoders."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch_geometric.nn import SAGEConv, TransformerConv, global_mean_pool
from torch_geometric.utils import to_dense_batch

from .representations import TemporalBatch


class SpatialEncoder(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden, kind, heads=4):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Linear(node_dim, hidden)
        if kind == "graphsage":
            self.spatial = SAGEConv(hidden, hidden)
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
        elif self.kind == "transformer":
            arc = torch.cat(
                (graph.branch_attr[graph.arc_branch_index], graph.arc_direction), dim=1
            )
            x = x + self.spatial(x, graph.edge_index, arc)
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
        else:
            x = x + self.spatial(x)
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
    """GraphSAGE per frame and a GRU over time on aligned physical branches."""

    def __init__(self, node_dim, edge_dim, hidden, horizon):
        super().__init__()
        self.spatial = SpatialEncoder(node_dim, edge_dim, hidden, "graphsage")
        self.edge_embedding = nn.Linear(hidden * 2 + edge_dim + 1, hidden)
        self.temporal = nn.GRUCell(hidden, hidden)
        self.decoder = EntityDecoder(hidden, hidden, horizon)

    def forward(self, batch: TemporalBatch) -> dict[str, Tensor]:
        state = batch.elapsed_s.new_zeros(
            (batch.elapsed_s.size(0), self.temporal.hidden_size)
        )
        for t, graph in enumerate(batch.frames):
            encoded = self.spatial(graph)
            left, right = graph.branch_index
            timing = torch.log1p(batch.elapsed_s[:, t : t + 1])
            embedded = self.edge_embedding(
                torch.cat(
                    (encoded[left], encoded[right], graph.branch_attr, timing), dim=1
                )
            )
            state = torch.where(
                graph.branch_present[:, None], self.temporal(embedded, state), state
            )
        return {"events": self.decoder(state)}


MODELS = {
    "mlp": lambda **options: StaticModel(kind="mlp", **options),
    "graphsage": lambda **options: StaticModel(kind="graphsage", **options),
    "transformer": lambda **options: StaticModel(kind="transformer", **options),
    "temporal": TemporalGraphModel,
}


def build_model(name, **options):
    if name not in MODELS:
        raise ValueError(f"unknown model: {name}")
    return MODELS[name](**options)

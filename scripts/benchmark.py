"""Measure inference on varied synthetic graph sizes under one CPU thread."""

import argparse
import statistics
from pathlib import Path
from time import perf_counter

import torch

from gridml.data import write_json
from gridml.domain import Branch, Bus, GridCase, OperatingCondition, Origin, Sample
from gridml.models import build_model
from gridml.representations import (
    EDGE_DIM,
    GLOBAL_DIM,
    NODE_DIM,
    batch_graphs,
    static_graph,
)


def sample(size):
    nodes = tuple(
        Bus(id=f"b{i}", kind="PQ" if i else "Slack", base_kv=110) for i in range(size)
    )
    edges = tuple(
        Branch(
            id=f"e{i}",
            from_bus=nodes[i].id,
            to_bus=nodes[i + 1].id,
            r_pu=0.02,
            x_pu=0.1,
        )
        for i in range(size - 1)
    )
    case = GridCase(
        id=f"bench-{size}",
        base_mva=100.0,
        frequency_hz=60.0,
        buses=nodes,
        branches=edges,
    )
    return Sample(
        id=case.id,
        case=case,
        condition=OperatingCondition(id=case.id, time_s=0),
        origin=Origin(source="synthetic benchmark", raw_id=case.id),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(41)
    results = []
    for kind in ("mlp", "graphsage", "transformer"):
        model = build_model(
            kind,
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            global_dim=GLOBAL_DIM,
            hidden=32,
            fields={"voltage": ("node", 2)},
        ).eval()
        for size in (8, 32, 128, 512):
            graph = batch_graphs([static_graph(sample(size))])
            with torch.inference_mode():
                for _ in range(5):
                    model(graph)
                timer = []
                for _ in range(25):
                    start = perf_counter()
                    out = model(graph)["voltage"]
                    timer.append((perf_counter() - start) * 1000)
            assert out.shape == (size, 2) and out.isfinite().all()
            results.append(
                {
                    "device": "cpu",
                    "threads": 1,
                    "model": kind,
                    "nodes": size,
                    "repeats": len(timer),
                    "median_ms": statistics.median(timer),
                    "p95_ms": statistics.quantiles(timer, n=20)[18],
                }
            )
    write_json(args.output, results)
    print(args.output)


if __name__ == "__main__":
    main()

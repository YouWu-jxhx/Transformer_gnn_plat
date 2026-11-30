"""Analytic and synthetic data for independent acceptance runs."""

import hashlib
import math
from pathlib import Path
from random import Random

from .data import write_json
from .domain import (
    Branch,
    BranchFlow,
    Bus,
    BusInput,
    BusState,
    CriticalityEvidence,
    EventLedgerCoverage,
    EventRecord,
    Generator,
    GridCase,
    GridSnapshot,
    LabelProtocol,
    Measurement,
    MeasurementSet,
    OperatingCondition,
    Origin,
    Power,
    Sample,
    SwitchState,
    Trajectory,
)
from .pf_stages import pf_fingerprint

ANALYTIC_SOURCE = "gridml:analytic-lossless-two-bus:v1"
SYNTHETIC_SOURCE = "gridml:synthetic-offline-fixture:v1"


def two_bus(index, rng):
    """Exact lossless model with b=0 and unity tap; derive PQ from solved V."""
    name = f"analytic-{index:04d}"
    case = GridCase(
        id="analytic-two-bus",
        base_mva=100,
        frequency_hz=60,
        buses=(
            Bus(id="slack:10", kind="Slack", base_kv=115),
            Bus(id="load:40", kind="PQ", base_kv=115),
        ),
        branches=(
            Branch(
                id="line:10-40:A",
                from_bus="slack:10",
                to_bus="load:40",
                r_pu=0,
                x_pu=0.2,
                rate_mva=100,
            ),
        ),
        generators=(
            Generator(
                id="g:10",
                bus="slack:10",
                pmin_mw=-100,
                pmax_mw=100,
                qmin_mvar=-100,
                qmax_mvar=100,
            ),
        ),
    )
    delta = -rng.uniform(0.008, 0.085)
    vm = rng.uniform(0.97, 1.005)
    pt = 500 * vm * math.sin(delta)
    qt = 500 * (vm**2 - vm * math.cos(delta))
    pf = -pt
    qf = 500 * (1 - vm * math.cos(delta))
    sf, st = Power(p_mw=pf, q_mvar=qf), Power(p_mw=pt, q_mvar=qt)
    condition = OperatingCondition(
        id=name,
        time_s=index,
        buses={
            "slack:10": BusInput(vm_set_pu=1, va_set_rad=0),
            "load:40": BusInput(p_mw=pt, q_mvar=qt),
        },
    )
    snapshot = GridSnapshot(
        time_s=index,
        source="reference",
        converged=True,
        buses={
            "slack:10": BusState(vm_pu=1, va_rad=0, p_mw=pf, q_mvar=qf),
            "load:40": BusState(vm_pu=vm, va_rad=delta, p_mw=pt, q_mvar=qt),
        },
        branches={
            "line:10-40:A": BranchFlow(
                from_end=sf,
                to_end=st,
                loading_fraction=max(math.hypot(pf, qf), math.hypot(pt, qt)) / 100,
            )
        },
        generators={"g:10": sf},
    )
    return Sample(
        id=name,
        case=case,
        condition=condition,
        snapshot=snapshot,
        origin=Origin(source=ANALYTIC_SOURCE, raw_id=name),
        groups={
            "operating_condition": f"bin:{int(-delta * 100)}",
            "topology": "two-bus",
        },
    )


def synthetic(index, rng):
    name = f"synthetic-{index:04d}"
    size = 4 + index % 4
    nodes = tuple(
        Bus(id=f"bus:{10 * i + 3}", kind="PQ" if i else "Slack", base_kv=110)
        for i in range(size)
    )
    branches = [
        Branch(
            id=f"line:{i * 7 + 2}",
            from_bus=nodes[i].id,
            to_bus=nodes[i + 1].id,
            x_pu=0.08 + 0.025 * i,
            r_pu=0.008 + 0.004 * i,
            rate_mva=80,
        )
        for i in range(size - 1)
    ]
    branches.append(
        branches[0].model_copy(
            update={"id": "line:parallel", "x_pu": 0.15, "r_pu": 0.02}
        )
    )
    case = GridCase(
        id=f"synthetic-{size}-bus",
        base_mva=100,
        frequency_hz=60,
        buses=nodes,
        branches=tuple(branches),
    )
    loads = [rng.uniform(5, 55) for _ in nodes]
    time = float(index * 20)
    condition = OperatingCondition(
        id=name,
        time_s=time,
        buses={
            bus.id: BusInput(p_mw=-load, q_mvar=-0.22 * load)
            if i
            else BusInput(vm_set_pu=1, va_set_rad=0)
            for i, (bus, load) in enumerate(zip(nodes, loads, strict=True))
        },
    )
    weights = {
        branch.id: min(
            0.96, max(0.02, (0.3 * i + loads[(i + 1) % size] / 43 - 0.24) / 1.8)
        )
        for i, branch in enumerate(branches)
    }
    susceptibility = {
        eid: sum(rng.random() < chance for _ in range(40)) / 40
        for eid, chance in weights.items()
    }
    faults = {eid: float(rng.random() < chance) for eid, chance in weights.items()}
    consequence = {
        branch.id: (i + 1) * loads[(i + 1) % size] / 100
        for i, branch in enumerate(branches)
    }
    future = sorted(
        range(len(branches)),
        key=lambda i: 0.4 * i + loads[(i + 1) % size] / 20 + rng.random() * 0.4,
        reverse=True,
    )[:3]
    states, events, frames = {}, [], []
    for step, elapsed in enumerate((0.0, 0.8, 2.0, 3.4, 5.1)):
        instant = time + elapsed
        if 1 <= step <= 3:
            branch = branches[future[step - 1]]
            states[branch.id] = SwitchState(in_service=False)
            events.append(
                EventRecord(
                    id=f"{name}:{step}",
                    kind="branch_trip",
                    device_id=branch.id,
                    time_s=instant,
                    source=SYNTHETIC_SOURCE,
                )
            )
        frames.append(
            GridSnapshot(
                time_s=instant,
                source="simulation",
                observed_devices=tuple(d.id for d in case.devices),
                states=dict(states),
                buses={
                    bus.id: BusState(vm_pu=1 - 0.001 * load - step * 0.005)
                    for bus, load in zip(nodes, loads, strict=True)
                },
            )
        )
    sensors = MeasurementSet(
        records=tuple(
            Measurement(
                device_id=bus.id,
                variable="vm",
                unit="pu",
                time_s=time + 0.25,
                source="synthetic-sensor",
                value=1 - load / 1000 if i % 3 != index % 3 else None,
                quality="valid" if i % 3 != index % 3 else "unobserved",
            )
            for i, (bus, load) in enumerate(zip(nodes, loads, strict=True))
        )
    )
    # The offline structural fixture shares a single baseline by construction.
    identity = pf_fingerprint(case, condition)
    return Sample(
        id=name,
        case=case,
        condition=condition,
        measurements=sensors,
        trajectory=Trajectory(
            id=f"episode:{name}",
            frames=tuple(frames),
            events=tuple(events),
            event_coverage=EventLedgerCoverage(
                start=frames[0].time_s,
                end=frames[-1].time_s,
                max_observation_gap_s=1.71,
            ),
        ),
        criticality_pairs={
            key: CriticalityEvidence(
                baseline_id=f"{name}:toy-control",
                intervention_id=f"{name}:toy-trip:{key}",
                baseline_outcome=0.0,
                intervention_outcome=value,
                intervention_source="gridml:synthetic-structural-outcome",
                intervention_offset=0.8,
                initial_disturbance=(),
                condition_fingerprint=identity,
                pre_history_sha256=hashlib.sha256(
                    frames[0].model_dump_json().encode()
                ).hexdigest(),
                outage_confirmed_at=0.8,
            )
            for key, value in consequence.items()
        },
        label_protocols={
            "susceptibility": LabelProtocol(
                source=SYNTHETIC_SOURCE,
                protocol="synthetic Monte Carlo",
                denominator=40,
                denominator_scope="uniform",
                distribution="independent Bernoulli per branch",
            )
        },
        labels={
            "fault_prediction": faults,
            "fault_identification": faults,
            "susceptibility": susceptibility,
            "criticality": consequence,
        },
        groups={
            "topology": f"chain-with-parallel:{size}",
            "initial_fault": f"position:{future[0]}",
            "operating_condition": f"mean:{int(sum(loads) / len(loads) // 5)}",
        },
        origin=Origin(source=SYNTHETIC_SOURCE, raw_id=name),
    )


def generate(directory: Path, count=64, seed=41) -> tuple[Path, Path]:
    if count < 6:
        raise ValueError("fixtures require at least six samples per source")
    rng = Random(seed)
    analytic, simulated = directory / "analytic.json", directory / "synthetic.json"
    write_json(
        analytic, [two_bus(i, rng).model_dump(mode="json") for i in range(count)]
    )
    write_json(
        simulated, [synthetic(i, rng).model_dump(mode="json") for i in range(count)]
    )
    return analytic, simulated

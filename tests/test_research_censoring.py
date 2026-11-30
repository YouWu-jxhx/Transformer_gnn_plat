from random import Random

from gridml.domain import (
    Bus,
    EventRecord,
    Load,
    Power,
    SimulationProvenance,
    SwitchState,
    Trajectory,
)
from gridml.fixtures import synthetic, two_bus
from gridml.pf_stages import power_flow_stages
from gridml.tasks import labels_for


def test_pf_scope_rejects_unseen_live_crossing_and_changed_load():
    sample = two_bus(1, Random(0))
    case = sample.case
    new_bus = Bus(id="outside", kind="PQ", base_kv=115)
    link = case.branches[0].model_copy(update={"id": "tie", "to_bus": new_bus.id})
    load = Load(id="demand", bus=case.buses[1].id, p_mw=10, q_mvar=2)
    scope = tuple([d.id for d in case.devices] + [load.id])
    case = case.model_copy(
        update={
            "buses": (*case.buses, new_bus),
            "branches": (*case.branches, link),
            "loads": (load,),
        }
    )
    frame = sample.snapshot.model_copy(
        update={
            "time_s": 0.0,
            "stage": "ac_pf_input",
            "converged": None,
            "voltage_setpoints": {"slack:10": 1},
            "observed_devices": scope,
            "loads": {load.id: Power(p_mw=10, q_mvar=2)},
        }
    )
    result = frame.model_copy(
        update={"time_s": 1.0, "stage": "ac_pf", "converged": True}
    )
    sim = SimulationProvenance(
        simulator="AC-CFM",
        schema_version=1,
        scenario_id="island",
        seed=1,
        case_sha256="case",
        status="completed_model",
        load_scale=1,
        states_recorded=True,
        terminal_available=True,
    )

    def with_frames(a, b):
        return sample.model_copy(
            update={
                "case": case,
                "snapshot": None,
                "simulation": sim,
                "trajectory": Trajectory(id="same", frames=(a, b)),
            }
        )

    assert not power_flow_stages(with_frames(frame, result))
    off = {"tie": SwitchState(in_service=False)}
    isolated = frame.model_copy(update={"states": off})
    (view,) = power_flow_stages(
        with_frames(isolated, result.model_copy(update={"states": off}))
    )
    assert view.case.buses == sample.case.buses and len(view.case.branches) == 1
    changed = result.model_copy(
        update={"states": off, "loads": {load.id: Power(p_mw=9, q_mvar=2)}}
    )
    assert not power_flow_stages(with_frames(isolated, changed))


def test_unknown_deenergization_is_not_a_fault_negative():
    sample = synthetic(0, Random(6))
    trail = sample.trajectory
    edge = sample.case.branches[0]
    frames = list(trail.frames[:3])
    frames[2] = frames[2].model_copy(
        update={"states": {edge.id: SwitchState(in_service=False)}}
    )
    modified = sample.model_copy(
        update={
            "trajectory": Trajectory(
                id="censored",
                frames=tuple(frames),
                event_coverage={
                    "start": frames[0].time_s,
                    "end": frames[-1].time_s,
                    "max_observation_gap_s": 1.3,
                },
            ),
            "labels": {},
        }
    )
    cascade = labels_for(modified, "cascade", history=2, horizon=1)["events"]
    assert not cascade.mask[0, 0] and cascade.mask[1:, 0].any()
    forecast = labels_for(modified, "fault_prediction", fault_window_seconds=2)[
        "fault_prediction"
    ]
    assert not forecast.mask[0, 0]
    explicit = EventRecord(
        id="proof",
        kind="branch_trip",
        device_id=edge.id,
        time_s=frames[2].time_s,
        source="confirmed",
    )
    with_trip = modified.model_copy(
        update={
            "trajectory": modified.trajectory.model_copy(update={"events": (explicit,)})
        }
    )
    assert (
        labels_for(with_trip, "cascade", history=2, horizon=1)["events"].values[0, 0]
        == 1
    )


def test_accfm_temporary_shunt_settings_are_local_to_the_solve():
    import numpy as np

    from gridml.accfm_states import Observations
    from gridml.domain import Shunt
    from gridml.physics import ac_quantities

    sample = two_bus(1, Random(0))
    first, second = sample.case.buses
    assets = (
        Shunt(id="capacitor", bus=first.id, b_pu=0.4),
        Shunt(id="mixed", bus=second.id, g_pu=0.01, b_pu=-0.2),
    )
    loads = tuple(
        Load(id=f"demand-{i}", bus=bus.id) for i, bus in enumerate(sample.case.buses)
    )
    case = sample.case.model_copy(update={"shunts": assets, "loads": loads})
    buses = np.zeros((2, 13))
    buses[:, 0] = [10, 40]
    buses[:, 1] = [3, 1]
    buses[:, 4] = [0, 1]
    buses[:, 5] = [40, -20]
    buses[:, 7] = 1
    adapter = Observations(case, {"pre_bus": buses, "pre_branch": [], "pre_gen": []})
    temporary = buses.copy()
    temporary[:, 5] = 0
    frame = adapter.snapshot(
        1, {"bus": temporary}, {"bus": [0, 1]}, stage="verification_pf_input"
    )
    assert not frame.states[assets[0].id].in_service
    assert assets[1].id not in frame.states
    assert (
        frame.shunt_admittances[assets[1].id].b_pu == 0
        and frame.shunt_admittances[assets[1].id].g_pu == 0.01
    )
    restored = adapter.snapshot(2, {"bus": buses}, {"bus": [0, 1]}, stage="ac_pf_input")
    assert (
        assets[0].id not in restored.states
        and restored.shunt_admittances[assets[0].id].b_pu == 0.4
    )
    voltage = {bus.id: 1 + 0j for bus in case.buses}
    solution = ac_quantities(
        case, voltage, frame.states, shunt_admittances=frame.shunt_admittances
    )
    assert (
        solution.injection_mva[first.id] == 0 and solution.injection_mva[second.id] == 1
    )

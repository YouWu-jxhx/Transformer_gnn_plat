from random import Random

import pytest
import torch
from test_research_protocols import _trial

from gridml.data import DatasetStore
from gridml.domain import EventRecord, Measurement, MeasurementSet, SwitchState
from gridml.experiment_data import (
    ExperimentConfig,
    experiment_model,
    model_example,
    pack_examples,
    prepare,
)
from gridml.experiments import run
from gridml.fixtures import synthetic
from gridml.inference import infer
from gridml.observations import ObservationChannel
from gridml.representations import Standardizer
from gridml.research_labels import (
    ConsequenceProtocol,
    InterventionPair,
    paired_criticality,
)
from gridml.tasks import labels_for, task_for


def trials():
    a = _trial("a", 4, loss=0.25)
    b = _trial("b", 4, trip=True, loss=0.1, intervention=True)
    pair = InterventionPair(
        baseline_id="a",
        intervention_id="b",
        branch_id=a.case.branches[0].id,
        intervention_source="controlled",
        intervention_offset=1,
    )
    spec = ConsequenceProtocol(
        id="round2", axis="seconds", horizon=2, outcome="ls_total"
    )
    return a, b, pair, spec


@pytest.mark.parametrize(
    "change,match",
    [
        ("history", "pre-history"),
        ("post_outage", "confirmed"),
        ("baseline_control", "not independently recorded"),
        ("other_control", "not independently recorded"),
        ("external", "external events"),
        ("offset", "not independently recorded"),
        ("already_off", "not in service"),
    ],
)
def test_criticality_rejects_mismatched_controlled_trajectory(change, match):
    a, b, pair, spec = trials()
    frames, events = b.trajectory.frames, b.trajectory.events
    if change == "history":
        key = next(iter(frames[0].buses))
        initial = frames[0].model_copy(
            update={
                "buses": {
                    **frames[0].buses,
                    key: frames[0].buses[key].model_copy(update={"vm_pu": 0.8}),
                }
            }
        )
        frames = (initial, *frames[1:])
    elif change == "post_outage":
        frames = (frames[0], frames[1].model_copy(update={"states": {}}), frames[2])
    elif change == "baseline_control":
        a = a.model_copy(
            update={"trajectory": a.trajectory.model_copy(update={"events": events})}
        )
    elif change == "other_control":
        events = (
            *events,
            events[0].model_copy(
                update={"id": "extra", "source": "an-extra-controller", "time_s": 2.0}
            ),
        )
    elif change == "external":
        events = (
            *events,
            EventRecord(
                id="external",
                device_id=pair.branch_id,
                kind="external_disturbance",
                source="field",
                time_s=2.0,
            ),
        )
    elif change == "offset":
        pair = pair.model_copy(update={"intervention_offset": 0.5})
    elif change == "already_off":
        initial = frames[0].model_copy(
            update={"states": {pair.branch_id: SwitchState(in_service=False)}}
        )
        frames = (initial, *frames[1:])
    b = b.model_copy(
        update={
            "trajectory": b.trajectory.model_copy(
                update={"frames": frames, "events": events}
            )
        }
    )
    with pytest.raises(ValueError, match=match):
        paired_criticality([a, b], [pair], spec)


@pytest.mark.parametrize("outcome", [0.1, 0.25, 0.45])
def test_criticality_every_sign_requires_new_pair_proof(outcome):
    a, b, pair, spec = trials()
    b = b.model_copy(
        update={
            "trajectory": b.trajectory.model_copy(
                update={"results": {"ls_total": outcome}}
            )
        }
    )
    (derived,) = paired_criticality([a, b], [pair], spec)
    assert labels_for(derived, "criticality")[
        "criticality"
    ].values.item() == pytest.approx(outcome - 0.25)
    for evidence in (
        {},
        {
            pair.branch_id: derived.criticality_pairs[pair.branch_id].model_copy(
                update={"pre_history_sha256": None}
            )
        },
    ):
        unchanged = derived.model_copy(update={"criticality_pairs": evidence})
        with pytest.raises(ValueError, match="verified matched"):
            labels_for(unchanged, "criticality")


def measurement_samples():
    rows = []
    for i in range(12):
        s = synthetic(i, Random(i))
        t, buses = s.condition.time_s, s.case.buses
        records = tuple(
            Measurement(
                device_id=b.id,
                variable="va",
                unit="deg",
                source="pmu",
                time_s=t + 0.1,
                value=179.0 if (i + j) % 2 else -179.0,
                uncertainty=0.1,
            )
            for j, b in enumerate(buses[:2])
        ) + (
            Measurement(
                device_id=buses[2].id,
                variable="va",
                unit="deg",
                source="pmu",
                time_s=t + 0.12,
                value=1234,
                quality="invalid",
            ),
            Measurement(
                device_id=s.case.branches[0].id,
                variable="p",
                unit="MW",
                source="scada",
                time_s=t + 0.1,
                value=1000.0 + 10 * i,
                uncertainty=70.0,
            ),
        )
        rows.append(
            s.model_copy(update={"measurements": MeasurementSet(records=records)})
        )
    return rows


@pytest.mark.parametrize("arch", ["edge_gnn", "transformer", "hetero"])
@pytest.mark.parametrize("multi", [True, False])
def test_measurement_layouts_periodic_training_fit_and_restore(arch, multi):
    samples = measurement_samples()
    channels = (
        (
            ObservationChannel(
                level="bus", variable="va", unit="deg", source="pmu", max_age_s=1.0
            ),
            ObservationChannel(
                level="branch", variable="p", unit="MW", source="scada", max_age_s=1.0
            ),
        )
        if multi
        else ()
    )
    config = ExperimentConfig(
        task="fault_identification",
        model=arch,
        observation_seconds=0.25,
        observation_variable="va",
        observation_unit="deg",
        observation_channels=channels,
    )
    split, normalizer, training, _, _ = prepare(samples, config)
    angle, *other = normalizer.parameters()["measurements"]
    assert abs(abs(angle["center"]) - 180.0) < 1e-5 and angle["scale"] == pytest.approx(
        1
    )
    if multi:
        assert other[0]["center"] > 1000.0
    edited = []
    for s in samples:
        if s.id not in split.train:
            records = tuple(
                r.model_copy(update={"value": 30.0}) for r in s.measurements.records
            )
            s = s.model_copy(update={"measurements": MeasurementSet(records=records)})
        edited.append(s)
    _, after, *_ = prepare(edited, config)
    assert after.parameters() == normalizer.parameters()
    chosen = samples[0]
    graph = model_example(chosen, config)
    restored = Standardizer.from_parameters(normalizer.parameters()).transform(graph)
    inputs = restored.data["bus"].x if arch == "hetero" else restored.data.x
    width = 7 if multi else 2
    assert abs(float(inputs[0, -width])) == pytest.approx(1.0)
    assert (
        inputs[2, -width : -width + 2].eq(0).all()
        if multi
        else inputs[2, -width:].eq(0).all()
    )
    if multi:
        assert inputs[2, -4].item() == 1.0
        assert inputs[3, -5].item() == 0.0
    task = task_for(config.task)
    model = experiment_model(config, task)
    assert torch.isfinite(model(pack_examples([restored], config))[config.task]).all()
    assert torch.isfinite(model(next(iter(training(0))).model_input)[config.task]).all()


def test_measurement_checkpoint_round_trip(tmp_path):
    data = measurement_samples()
    version = DatasetStore(tmp_path).save(data)
    config = ExperimentConfig(
        task="fault_identification",
        model="hetero",
        observation_seconds=0.25,
        observation_variable="va",
        observation_unit="deg",
        epochs=1,
        hidden=8,
    )
    directory, report = run(tmp_path, version, config)
    assert report["preprocessing"]["measurements"]
    assert all(
        row["prediction"] is not None
        for row in infer(tmp_path, version, directory / "best.pt")
        if row["eligible"]
    )

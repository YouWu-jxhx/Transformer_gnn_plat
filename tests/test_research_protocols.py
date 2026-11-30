from random import Random

import pytest
import torch

from gridml.domain import (
    EventLedgerCoverage,
    EventRecord,
    InitialFault,
    Measurement,
    MeasurementSet,
    SimulationProvenance,
    SwitchState,
    Trajectory,
)
from gridml.event_evaluation import criticality_report, event_report
from gridml.experiment_data import (
    ExperimentConfig,
    experiment_model,
    model_example,
    pack_examples,
)
from gridml.fixtures import synthetic, two_bus
from gridml.observations import ObservationChannel, observation_coverage
from gridml.research_labels import (
    ConsequenceProtocol,
    ExposureProtocol,
    InterventionPair,
    aggregate_susceptibility,
    paired_criticality,
)
from gridml.tasks import labels_for, make_target, task_for


def _record(episode, target, prediction, lead=1, split=0):
    return {
        "valid": True,
        "prediction": prediction,
        "target": target,
        "episode_id": episode,
        "entity_id": "l",
        "time_s": 3.0,
        "time_axis": "seconds",
        "input_end": 3 - lead,
        "target_start": 2.0,
        "event_ids": ["trip"] if target else [],
        "event_coordinates": {"trip": 3.0} if target else {},
        "channel": f"step_{lead}",
        "window_id": f"{episode}-{lead}-{split}",
    }


def test_cascade_threshold_uses_validation_and_deduplicates_windows():
    validation = [_record("validation", 1, 0.4), _record("validation", 0, 0.2)]
    training = [_record("training", 1, 0.9), _record("training", 0, 0.1)]
    test = [
        _record("test", 1, 0.8, 2),
        _record("test", 1, 0.3),
        _record("test", 0, 0.05),
    ]
    report = event_report(test, validation, training)
    assert report["threshold"] == 0.4
    assert (
        report["unique_positive_events"] == 1 and report["valid_line_time_labels"] == 3
    )
    assert report["independent_opportunity_count"] == 2
    assert report["minimum_support_check"] == "insufficient"
    assert report["unique_opportunity_metrics"]["recall"] == 0
    assert report["baselines"]["train_frequency"]["brier"] == pytest.approx(0.25)
    assert event_report(test, validation[:1], training)["threshold"] == 0.5


def test_event_loss_uses_positive_weight_and_mask():
    target = make_target([(1,), (None,), (0,)], 1)
    logits = {"fault_prediction": torch.zeros((3, 1))}
    labels = {"fault_prediction": target}
    plain = task_for("fault_prediction").loss(logits, labels)
    weighted = task_for("fault_prediction", pos_weight=3).loss(logits, labels)
    focal = task_for("fault_prediction", focal_gamma=2).loss(logits, labels)
    assert weighted.item() == pytest.approx(2 * plain.item())
    assert focal.item() == pytest.approx(0.25 * plain.item())


def test_multiple_measurements_use_cutoff_for_bus_and_branch_and_both_graphs():
    sample = synthetic(1, Random(9))
    now = sample.condition.time_s
    node, edge = sample.case.buses[0].id, sample.case.branches[0].id

    def measure(device, variable, value, elapsed, **options):
        return Measurement(
            device_id=device,
            variable=variable,
            unit="pu",
            time_s=now + elapsed,
            source="pmu",
            value=value,
            **options,
        )

    sample = sample.model_copy(
        update={
            "measurements": MeasurementSet(
                records=(
                    measure(node, "vm", 0.97, 0.1, uncertainty=0.01),
                    measure(node, "vm", 1.09, 0.7),
                    measure(edge, "current", 3.0, 0.2),
                    measure(edge, "current", 20.0, 0.3, quality="invalid"),
                    measure(node, "angle", 0.02, -0.8),
                )
            )
        }
    )
    channels = (
        ObservationChannel(
            level="bus", variable="vm", unit="pu", source="pmu", max_age_s=0.6
        ),
        ObservationChannel(
            level="bus", variable="angle", unit="pu", source="pmu", max_age_s=0.6
        ),
        ObservationChannel(
            level="branch", variable="current", unit="pu", source="pmu", max_age_s=0.6
        ),
    )
    mandatory = channels[0].model_copy(update={"minimum_coverage": 0.9})
    stats = observation_coverage(sample, (mandatory, channels[2]), now + 0.5)
    assert stats[0]["valid"] == 1 and not stats[0]["meets_minimum"]
    assert stats[1]["valid"] == 0 and stats[1]["meets_minimum"]
    for arch in ("edge_gnn", "hetero"):
        config = ExperimentConfig(
            task="fault_identification",
            model=arch,
            observation_seconds=0.5,
            observation_channels=channels,
        )
        graph = model_example(sample, config)
        if arch == "edge_gnn":
            x, edge_x = graph.data.x, graph.data.branch_attr
        else:
            x, edge_x = graph.data["bus"].x, graph.data["branch"].x
        assert x[0, -14:-7].tolist() == pytest.approx([0.97, 1, 1, 0, 0.4, 0.01, 1])
        assert x[0, -7:].tolist() == [0.0] * 7
        assert edge_x[0, -7:].tolist() == pytest.approx(
            [0.0, 0.0, 1.0, 1.0, 0.2, 0.0, 0.0]
        )
        task = task_for(config.task)
        assert experiment_model(config, task)(pack_examples([graph], config))[
            config.task
        ].shape == (len(sample.case.branches), 1)


def _trial(key, seed, *, trip=False, censored=False, loss=0.1, intervention=False):
    base = two_bus(1, Random(7))
    lid = base.case.branches[0].id
    ids = tuple(d.id for d in base.case.devices)
    frame = base.snapshot.model_copy(update={"time_s": 0, "observed_devices": ids})
    after = frame.model_copy(
        update={
            "time_s": 1,
            "observed_devices": tuple(x for x in ids if x != lid) if censored else ids,
            "states": {lid: SwitchState(in_service=False)} if trip else {},
        }
    )
    end = after.model_copy(update={"time_s": 2})
    events = (
        (
            EventRecord(
                id="trip",
                kind="branch_trip",
                device_id=lid,
                time_s=1.0,
                source="controlled" if intervention else "event-ledger",
                source_kind="controlled_intervention" if intervention else None,
            ),
        )
        if trip
        else ()
    )
    return base.model_copy(
        update={
            "id": key,
            "condition": base.condition.model_copy(update={"time_s": 0}),
            "trajectory": Trajectory(
                id=key,
                frames=(frame, after, end),
                events=events,
                results={"ls_total": loss},
                terminal=end,
                event_coverage=EventLedgerCoverage(
                    start=0, end=2, max_observation_gap_s=1
                ),
            ),
            "simulation": SimulationProvenance(
                simulator="mock",
                schema_version=1,
                scenario_id=key,
                seed=seed,
                case_sha256="case",
                status="completed_model",
                load_scale=1,
                states_recorded=True,
                terminal_available=True,
            ),
            "initial_fault": InitialFault(id="shared", device_ids=("g:10",)),
        }
    )


def test_susceptibility_uses_exposure_deduplicates_and_censors():
    a, b = _trial("a", 1, trip=True), _trial("b", 2)
    duplicate_event = a.trajectory.events[0].model_copy(update={"id": "reexport-trip"})
    duplicate = a.model_copy(
        update={
            "id": "a_copy",
            "trajectory": a.trajectory.model_copy(
                update={"id": "reexport", "events": (duplicate_event,)}
            ),
        }
    )
    excluded = _trial("c", 3, censored=True)
    rows, audit = aggregate_susceptibility(
        [a, duplicate, b, excluded],
        ExposureProtocol(
            id="distribution-v1", distribution="predeclared", axis="seconds", window=2
        ),
    )
    label = rows[0].exposure_estimates[a.case.branches[0].id]
    assert (label.failures, label.trials) == (1, 2)
    assert 0 < label.lower < 0.5 < label.upper < 1
    assert audit == {"duplicate": 1, "censored_branch_trial": 1}
    targets = labels_for(rows[0], "susceptibility")["susceptibility"]
    assert targets.values.item() == 0.5 and targets.weight.item() == 2


def test_criticality_verifies_pairs_and_preserves_signed_difference():
    a, b = (
        _trial("a", 4, loss=0.25),
        _trial("b", 4, trip=True, loss=0.1, intervention=True),
    )
    branch = a.case.branches[0].id
    pair = InterventionPair(
        baseline_id="a",
        intervention_id="b",
        branch_id=branch,
        intervention_source="controlled",
        intervention_offset=1,
    )
    protocol = ConsequenceProtocol(
        id="one", axis="seconds", horizon=2, outcome="ls_total"
    )
    (result,) = paired_criticality([a, b], [pair], protocol)
    assert labels_for(result, "criticality")[
        "criticality"
    ].values.item() == pytest.approx(-0.15)
    assert result.criticality_pairs[branch].baseline_id == a.id
    with pytest.raises(ValueError, match="not independently recorded"):
        paired_criticality(
            [a, b], [pair.model_copy(update={"intervention_source": "wrong"})], protocol
        )
    with pytest.raises(ValueError, match="operating conditions"):
        paired_criticality(
            [a, b.model_copy(update={"condition": two_bus(1, Random(10)).condition})],
            [pair],
            protocol,
        )
    other = result.model_copy(update={"id": "separate"})
    report = criticality_report(
        [
            {"valid": True, "sample_id": result.id, "target": -0.2, "prediction": -0.1},
            {"valid": True, "sample_id": result.id, "target": 0.1, "prediction": 0.2},
            {
                "valid": True,
                "sample_id": other.id,
                "target": 100.0,
                "prediction": -10.0,
            },
        ],
        {s.id: s for s in (result, other)},
    )
    assert report["macro"]["spearman"] == pytest.approx(1.0)
    assert report["macro"]["spearman_groups"] == 1

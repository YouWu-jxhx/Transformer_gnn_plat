from dataclasses import asdict
from random import Random

from test_research_protocols import _trial
from test_round2_exposure import make_case

from gridml.domain import EventRecord, LabelProtocol
from gridml.event_evaluation import (
    event_report,
    fault_operating_point,
    fault_prediction_report,
    independent_opportunities,
)
from gridml.experiment_outputs import physics_summary
from gridml.fixtures import two_bus
from gridml.physics import validate_ac
from gridml.physics_loss import ac_case_input, batch_residual_terms
from gridml.research_labels import ExposureProtocol, aggregate_susceptibility
from gridml.task_inputs import event_quality
from gridml.tasks import labels_for


def test_fault_uses_validation_threshold_and_ignores_uncertain_labels():
    validation = [
        {"valid": True, "target": 1.0, "prediction": 0.4},
        {"valid": True, "target": 0.0, "prediction": 0.2},
    ]
    test = [
        {"valid": True, "target": 1.0, "prediction": 0.45},
        {"valid": False, "target": None, "prediction": None},
    ]
    chosen = fault_operating_point(validation)
    report = fault_prediction_report(test, chosen)
    assert report["validation_threshold"] == 0.4 and report["fixed_threshold"] == 0.5
    assert report["unknown"] == 1
    assert report["fixed_metrics"]["recall"] == 0
    assert report["validation_threshold_metrics"]["recall"] == 1


def test_actual_event_coordinate_determines_shortest_lead():
    common = {
        "valid": True,
        "target": 1.0,
        "episode_id": "e",
        "entity_id": "l",
        "channel": "step_1",
        "time_axis": "seconds",
        "event_ids": ["trip"],
        "event_coordinates": {"trip": 4.0},
    }
    long = {
        **common,
        "input_end": 1.0,
        "target_start": 2.0,
        "time_s": 4.0,
        "window_id": "old",
        "prediction": 0.7,
    }
    short = {
        **common,
        "input_end": 3.0,
        "target_start": 3.0,
        "time_s": 9.0,
        "window_id": "new",
        "prediction": 0.3,
    }
    (winner,) = independent_opportunities([long, short])
    assert winner["window_id"] == "new" and winner["lead"] == 1.0
    assert (
        len(
            independent_opportunities(
                [long, {**short, "operating_condition": "distinct"}]
            )
        )
        == 2
    )
    negative = {**long, "target": 0.0, "event_ids": [], "event_coordinates": {}}
    report = event_report([negative], [long, negative], [long, negative])
    assert report["window_metrics"]["average_precision"] is None
    assert report["window_metrics"]["roc_auc"] is None


def test_window_exposure_does_not_require_terminal_and_deduplicates_reexports():
    source = _trial("a", 4, trip=True)
    source = source.model_copy(
        update={
            "simulation": source.simulation.model_copy(
                update={"terminal_available": False}
            ),
            "trajectory": source.trajectory.model_copy(update={"terminal": None}),
        }
    )
    copy = source.model_copy(
        update={
            "id": "copy",
            "simulation": source.simulation.model_copy(
                update={"plan_sha256": "repacked"}
            ),
            "trajectory": source.trajectory.model_copy(update={"id": "copy"}),
        }
    )
    rows, audit = aggregate_susceptibility(
        [source, copy],
        ExposureProtocol(id="short", distribution="fixture", axis="seconds", window=2),
    )
    (estimate,) = rows[0].exposure_estimates.values()
    assert (estimate.failures, estimate.trials) == (1, 1)
    assert audit == {"duplicate": 1}


def test_unknown_event_and_mismatched_device_are_explicit_and_censor_negatives():
    sample = make_case((0, 1, 2))
    key = sample.case.buses[0].id
    events = (
        EventRecord(
            id="one",
            kind="unmodeled_alarm",
            device_id=key,
            time_s=1.0,
            source="recorded",
        ),
        EventRecord(
            id="two", kind="branch_trip", device_id=key, time_s=2.0, source="recorded"
        ),
    )
    sample = sample.model_copy(
        update={"trajectory": sample.trajectory.model_copy(update={"events": events})}
    )
    assert event_quality(sample) == (
        "event_device_mismatch:branch_trip",
        "unmapped_event_type:unmodeled_alarm",
    )
    target = labels_for(
        sample, "cascade", history=1, horizon=2, allow_unverified_events=True
    )["events"]
    assert not target.mask.any()


def test_external_fault_labels_cannot_create_unobserved_negatives():
    base = make_case((0, 1, 2), missing=(1.0, "line:10-40:A"))
    protocol = LabelProtocol(
        source="field", protocol="aligned", time_axis="seconds", window=2
    )
    labels = {"fault_prediction": {"line:10-40:A": 0}}
    sample = base.model_copy(
        update={"labels": labels, "label_protocols": {"fault_prediction": protocol}}
    )
    assert not labels_for(sample, "fault_prediction", fault_window_seconds=2)[
        "fault_prediction"
    ].mask.any()


def test_operating_limits_separate_from_equations_and_masked_in_training_when_exceeded():
    sample = two_bus(0, Random(1))
    overloaded = sample.case.branches[0].model_copy(update={"rate_mva": 1.0})
    sample = sample.model_copy(
        update={"case": sample.case.model_copy(update={"branches": (overloaded,)})}
    )
    point = sample.snapshot
    branch = point.branches[overloaded.id]
    point = point.model_copy(
        update={
            "branches": {
                overloaded.id: branch.model_copy(
                    update={"loading_fraction": branch.loading_fraction * 100}
                )
            }
        }
    )
    sample = sample.model_copy(update={"snapshot": point})
    checks = [asdict(row) for row in validate_ac(sample.case, sample.condition, point)]
    summary = physics_summary(
        [{"prediction": [{"name": "prediction_value_domain", "passed": True}, *checks]}]
    )
    assert summary["equation_consistency"]["passed"] == 1
    assert summary["operating_limits"]["failed"] == 1
    labels = labels_for(sample, "power_flow")
    terms = batch_residual_terms(
        {key: target.values for key, target in labels.items()},
        (ac_case_input(sample, safety_terms=("thermal_bounds",)),),
        {"thermal_bounds": 1.0, "terminal_flow": 1.0},
    )
    assert terms["thermal_bounds"][1] == 0 and terms["terminal_flow"][1] == 4

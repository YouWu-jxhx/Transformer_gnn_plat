from random import Random

import pytest

from gridml.domain import (
    EventLedgerCoverage,
    EventRecord,
    GridSnapshot,
    SwitchState,
    Trajectory,
)
from gridml.fixtures import two_bus
from gridml.tasks import labels_for


def make_case(
    times,
    *,
    axis="seconds",
    missing=None,
    offline=None,
    trip=None,
    null_scope=False,
    gap=2,
    attested=True,
):
    sample = two_bus(1, Random(1))
    edge = sample.case.branches[0]
    devices = tuple(d.id for d in sample.case.devices)
    frames = [
        GridSnapshot(
            time_s=t,
            source="simulation",
            observed_devices=None
            if null_scope
            else tuple(key for key in devices if missing != (t, key)),
            states={edge.id: SwitchState(in_service=False)} if offline == t else {},
        )
        for t in times
    ]
    events = (
        ()
        if trip is None
        else (
            EventRecord(
                id="target-trip",
                kind="branch_trip",
                device_id=edge.id,
                source="audited-ledger",
                time_s=trip,
            ),
        )
    )
    return sample.model_copy(
        update={
            "condition": sample.condition.model_copy(update={"time_s": times[0]}),
            "trajectory": Trajectory(
                id="test-episode",
                frames=tuple(frames),
                events=events,
                time_axis=axis,
                event_coverage=(
                    EventLedgerCoverage(
                        start=times[0],
                        end=times[-1],
                        max_observation_gap_s=gap if axis == "seconds" else None,
                    )
                    if attested and len(times) > 1
                    else None
                ),
            ),
            "snapshot": None,
        }
    )


@pytest.mark.parametrize(
    "times,missing,offline,null_scope",
    [
        ((0, 4), None, None, False),
        ((0, 0.3, 4), None, None, False),
        ((0, 0.3, 2), (0.3, "line:10-40:A"), None, False),
        ((0, 0.3, 2), (0.3, "load:40"), None, False),
        ((0, 0.3, 2), None, 0.3, False),
        ((0, 2), (0, "line:10-40:A"), None, False),
        ((0, 2), None, None, True),
    ],
)
def test_fault_window_masks_unknown_or_censored_exposure(
    times, missing, offline, null_scope
):
    data = make_case(times, missing=missing, offline=offline, null_scope=null_scope)
    assert not labels_for(data, "fault_prediction", fault_window_seconds=2)[
        "fault_prediction"
    ].mask.item()


def test_only_cutoff_state_cannot_support_label():
    data = make_case((0,))
    with pytest.raises(ValueError, match="complete outcome observation"):
        labels_for(data, "fault_prediction", fault_window_seconds=2)


@pytest.mark.parametrize(
    "when,expected", [(0.0, None), (1.7, 1.0), (2.0, 1.0), (None, 0.0)]
)
def test_fault_event_open_left_closed_right(when, expected):
    data = make_case((0, 0.7, 2), trip=when)
    target = labels_for(data, "fault_prediction", fault_window_seconds=2)[
        "fault_prediction"
    ]
    assert target.mask.item() == (expected is not None)
    if expected is not None:
        assert target.values.item() == expected


def test_gap_in_journal_prevents_both_negative_and_positive_exposure():
    for trip in (None, 3):
        data = make_case((0, 2, 3), axis="journal_step", trip=trip)
        target = labels_for(data, "fault_prediction", fault_window_steps=3)[
            "fault_prediction"
        ]
        assert not target.mask.item()


@pytest.mark.parametrize(
    "missing,trip,expected",
    [
        ((1.0, "load:40"), 2.0, None),
        ((2.0, "load:40"), 2.0, 1.0),
        ((2.0, "line:10-40:A"), None, None),
    ],
)
def test_cascade_uses_event_evidence_before_trip_and_observed_negative_end(
    missing, trip, expected
):
    data = make_case((0, 1, 2), missing=missing, trip=trip)
    target = labels_for(data, "cascade", history=2, horizon=1)["events"]
    assert target.mask.item() == (expected is not None)
    if expected is not None:
        assert target.values.item() == expected


def test_decimal_seconds_keep_the_recorded_endpoint():
    data = make_case((0.1, 0.2, 0.3))
    target = labels_for(data, "fault_prediction", fault_window_seconds=0.2)[
        "fault_prediction"
    ]
    assert target.mask.item() and target.values.item() == 0.0


def test_null_scope_with_empty_records_is_still_unknown():
    from gridml.domain import BranchFlow, BusState, Power

    data = make_case((0, 2), null_scope=True)
    inventory = data.case
    frames = tuple(
        f.model_copy(
            update={
                "buses": {b.id: BusState() for b in inventory.buses},
                "branches": {
                    edge.id: BranchFlow(from_end=Power(), to_end=Power())
                    for edge in inventory.branches
                },
            }
        )
        for f in data.trajectory.frames
    )
    data = data.model_copy(
        update={"trajectory": data.trajectory.model_copy(update={"frames": frames})}
    )
    assert not labels_for(data, "fault_prediction", fault_window_seconds=2)[
        "fault_prediction"
    ].mask.any()

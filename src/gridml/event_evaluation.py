"""Validation-only operating threshold and dependence-aware event evaluation."""

from collections import Counter, defaultdict

import numpy as np

from . import metrics


def _valid(rows):
    return [row for row in rows if row["valid"]]


def _scores(rows, values=None, threshold=0.5):
    return metrics.binary(
        [r["target"] for r in rows],
        [r["prediction"] for r in rows] if values is None else values,
        threshold=threshold,
    )


def independent_opportunities(rows):
    """Use shortest available lead once per event or exact negative interval."""
    chosen = {}
    for row in _valid(rows):
        prefix = (
            row.get("network_case"),
            row.get("operating_condition"),
            row["episode_id"],
            row["entity_id"],
            row["time_axis"],
        )
        end = row.get("journal_step", row["time_s"])
        keys = (
            [(prefix, "event", event) for event in row["event_ids"]]
            if row["target"]
            else [(prefix, "interval", row["target_start"], end)]
        )
        if not keys:
            raise ValueError("positive event label has no physical event provenance")
        for key in keys:
            event = key[-1] if row["target"] else None
            coordinate = row.get("event_coordinates", {}).get(event)
            if event is not None and coordinate is None:
                raise ValueError(
                    "positive event opportunity requires its recorded coordinate"
                )
            if coordinate is not None and not row["target_start"] < coordinate <= end:
                raise ValueError("event coordinate lies outside prediction interval")
            rank = (
                (coordinate if coordinate is not None else end) - row["input_end"],
                end,
                row["window_id"],
            )
            if key not in chosen or rank < chosen[key][0]:
                selected = (
                    {**row, "event_coordinate": coordinate, "lead": rank[0]}
                    if event
                    else row
                )
                chosen[key] = rank, selected
    return [row for _, row in chosen.values()]


def choose_threshold(validation):
    return _threshold(
        independent_opportunities(validation), "validation_unique_opportunities_max_f1"
    )


def _threshold(rows, selection):
    if {row["target"] for row in rows} != {0, 1}:
        return 0.5, "fixed_default_validation_lacks_both_classes"
    p = np.asarray([r["prediction"] for r in rows], dtype=float)
    y = np.asarray([r["target"] for r in rows], dtype=float)
    order = np.argsort(-p, kind="stable")
    p, y = p[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    f1 = 2 * np.cumsum(y)[ends] / (1 + ends + y.sum())
    return float(p[ends[np.argmax(f1)]]), selection


def fault_operating_point(validation):
    return _threshold(_valid(validation), "validation_fault_labels_max_f1")


def fault_prediction_report(test, operating_point):
    threshold, selection = operating_point
    rows = _valid(test)
    return {
        "fixed_threshold": 0.5,
        "validation_threshold": threshold,
        "threshold_selection": selection,
        "unknown": len(test) - len(rows),
        "fixed_metrics": _scores(rows),
        "validation_threshold_metrics": _scores(rows, threshold=threshold),
    }


def criticality_report(predictions, samples):
    groups = defaultdict(list)
    for row in _valid(predictions):
        sample = samples[row["sample_id"]]
        condition = sample.groups.get("operating_condition", sample.condition.id)
        groups[(sample.case.id, condition, sample.id)].append(row)
    reports = [
        {
            "network_case": case,
            "operating_condition": condition,
            "sample_id": key,
            **metrics.ranking(
                [r["target"] for r in rows],
                [r["prediction"] for r in rows],
                signed=True,
            ),
        }
        for (case, condition, key), rows in sorted(groups.items())
    ]
    macro = {}
    for key in ("spearman", "ndcg_at_5"):
        values = [row[key] for row in reports if row[key] is not None and row["n"] >= 2]
        macro[key] = float(np.mean(values)) if values else None
        macro[f"{key}_groups"] = len(values)
    return {"by_network_condition_and_baseline": reports, "macro": macro}


def event_report(test, validation, training, *, operating_point=None):
    threshold, selection = (
        operating_point if operating_point is not None else choose_threshold(validation)
    )
    windows = _valid(test)
    independent = independent_opportunities(test)
    by_episode = defaultdict(list)
    stages = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(list))
    for row in independent:
        by_episode[row["episode_id"]].append(row)
        for axis in ("network_case", "operating_condition", "initial_fault"):
            groups[axis][row.get(axis) or "unknown"].append(row)
    for row in windows:
        stages[row["channel"]].append(row)
    frequency = defaultdict(list)
    train_independent = independent_opportunities(training)
    for row in train_independent:
        frequency[row["channel"]].append(row["target"])
    priors = {stage: sum(values) / len(values) for stage, values in frequency.items()}
    train_targets = [r["target"] for r in train_independent]
    overall = sum(train_targets) / len(train_targets) if train_targets else 0.0
    positive_episodes = sum(
        any(r["target"] for r in rows) for rows in by_episode.values()
    )
    reasons = []
    if len(by_episode) < 2:
        reasons.append("fewer_than_two_test_episodes")
    if positive_episodes < 2:
        reasons.append("fewer_than_two_positive_test_episodes")
    if {r["target"] for r in independent} != {0, 1}:
        reasons.append("test_lacks_both_classes")
    episode_scores = {
        key: _scores(rows, threshold=threshold)
        for key, rows in sorted(by_episode.items())
    }
    macro = {}
    for key in ("average_precision", "roc_auc", "brier", "f1"):
        values = [
            row[key] for row in episode_scores.values() if row.get(key) is not None
        ]
        macro[key] = float(np.mean(values)) if values else None
        macro[f"{key}_episodes"] = len(values)
    all_episodes = {r["episode_id"] for r in test}
    labels = Counter(bool(r["target"]) for r in windows)
    return {
        "threshold": threshold,
        "threshold_selection": selection,
        "test_episodes": len(all_episodes),
        "test_episodes_with_labels": len(by_episode),
        "positive_test_episodes": positive_episodes,
        "unique_positive_events": sum(bool(r["target"]) for r in independent),
        "valid_line_time_labels": len(windows),
        "unknown_line_time_labels": len(test) - len(windows),
        "line_time_positive_fraction": labels[True] / len(windows) if windows else None,
        "independent_opportunity_count": len(independent),
        "deduplicated_opportunity_count": len(independent),
        "statistical_unit": "episode or prospectively independent scenario; opportunity rows remain correlated",
        "minimum_support_check": "insufficient" if reasons else "met",
        "insufficiency": reasons,
        "window_metrics": _scores(windows, threshold=threshold),
        "unique_opportunity_metrics": _scores(independent, threshold=threshold),
        "by_stage": {
            key: _scores(rows, threshold=threshold) for key, rows in stages.items()
        },
        "episode_macro": macro,
        "by_episode": {
            key: {
                **episode_scores[key],
                "window_labels": sum(r["episode_id"] == key for r in windows),
            }
            for key, rows in sorted(by_episode.items())
        },
        "by_group": {
            axis: {
                key: _scores(rows, threshold=threshold) for key, rows in group.items()
            }
            for axis, group in groups.items()
        },
        "baselines": {
            "always_negative": _scores(independent, [0.0] * len(independent)),
            "train_frequency": _scores(
                independent, [priors.get(r["channel"], overall) for r in independent]
            ),
        },
        "train_frequency_by_stage": priors,
    }

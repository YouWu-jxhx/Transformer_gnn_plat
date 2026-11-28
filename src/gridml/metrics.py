"""Evaluation on explicitly masked observations."""

import math

import numpy as np
from scipy.stats import rankdata


def regression(truth, prediction, *, weights=None) -> dict:
    y = np.asarray(truth, dtype=float).reshape(-1)
    p = np.asarray(prediction, dtype=float).reshape(-1)
    if not len(y):
        return {"n": 0}
    error = p - y
    weight = (
        np.asarray(weights, dtype=float).reshape(-1) if weights is not None else None
    )
    if weight is not None and (
        weight.shape != y.shape or not np.isfinite(weight).all() or (weight <= 0).any()
    ):
        raise ValueError(
            "regression weights must be finite and positive and match the observations"
        )
    mse = np.average(np.square(error), weights=weight)
    variance = np.average(np.square(y - np.average(y, weights=weight)), weights=weight)
    return {
        "n": len(y),
        "mae": float(np.average(np.abs(error), weights=weight)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(1 - mse / variance) if variance > 0 else None,
    }


def binary(truth, probability, bins: int = 10, *, threshold: float = 0.5) -> dict:
    y = np.asarray(truth, dtype=float).reshape(-1)
    p = np.asarray(probability, dtype=float).reshape(-1)
    if not len(y):
        return {"n": 0}
    if not np.isin(y, [0, 1]).all() or not np.all((p >= 0) & (p <= 1)) or bins < 1:
        raise ValueError("binary metrics require 0/1 labels and probabilities in [0,1]")
    pos = int(y.sum())
    if not 0 <= threshold <= 1:
        raise ValueError("binary threshold must be in [0,1]")
    chosen = p >= threshold
    tp = np.sum(y[chosen])
    precision = float(tp / chosen.sum()) if chosen.any() else 0.0
    recall = float(tp / pos) if pos else 0.0
    neg = len(y) - pos
    ranks = rankdata(p)
    auc = (
        (ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
        if pos and neg
        else None
    )
    order = np.argsort(-p, kind="stable")
    ys, scores = y[order], p[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(y) - 1]
    cumulative = np.cumsum(ys)[ends]
    ap = (
        np.sum(np.diff(np.r_[0, cumulative]) * cumulative / (ends + 1)) / pos
        if pos
        else None
    )
    idx = np.minimum((p * bins).astype(int), bins - 1)
    calibration = []
    for j in range(bins):
        sel = idx == j
        if sel.any():
            calibration.append(
                {
                    "bin": j,
                    "n": int(sel.sum()),
                    "probability": float(p[sel].mean()),
                    "frequency": float(y[sel].mean()),
                }
            )
    ece = sum(
        row["n"] / len(y) * abs(row["probability"] - row["frequency"])
        for row in calibration
    )
    return {
        "n": len(y),
        "positives": pos,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "average_precision": float(ap) if ap is not None else None,
        "roc_auc": float(auc) if auc is not None else None,
        "brier": float(np.square(p - y).mean()),
        "ece": ece,
        "calibration": calibration,
    }


def ranking(truth, prediction, *, signed: bool = False) -> dict:
    y = np.asarray(truth, dtype=float).reshape(-1)
    p = np.asarray(prediction, dtype=float).reshape(-1)
    k = min(5, len(y))
    if k == 0:
        return {"n": 0}
    if np.any(y < 0):
        if not signed:
            raise ValueError("NDCG targets must be nonnegative")
        y = y - y.min()
    weights = 1 / np.log2(np.arange(k) + 2)
    ideal = float(np.sort(y)[::-1][:k] @ weights)
    order = np.argsort(-p, kind="stable")
    ranked = y[order].copy()
    # Expected DCG across ties is invariant to file order or stable device ID order.
    for first, last in zip(
        np.r_[0, np.flatnonzero(np.diff(p[order])) + 1],
        np.r_[np.flatnonzero(np.diff(p[order])) + 1, len(y)],
    ):
        ranked[first:last] = ranked[first:last].mean()
    rho = None
    if len(np.unique(y)) > 1 and len(np.unique(p)) > 1:
        value = float(np.corrcoef(rankdata(y), rankdata(p))[0, 1])
        rho = value if math.isfinite(value) else None
    return {
        "n": len(y),
        "spearman": rho,
        "ndcg_at_5": float(ranked[:k] @ weights / ideal) if ideal else None,
    }

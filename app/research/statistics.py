"""Post-threshold statistical comparisons for research runs.

All comparisons assume operating thresholds were frozen before the test split.
Bootstrap resampling here only measures uncertainty around the already-selected
predictions; it does not retune thresholds on the test sample.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _metric_from_predictions(pred, labels, metric: str) -> float:
    pred = np.asarray(pred, dtype=int)
    labels = np.asarray(labels, dtype=int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    if metric == "precision":
        return tp / max(tp + fp, 1)
    if metric == "recall":
        return tp / max(tp + fn, 1)
    if metric == "f1":
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        return 2 * p * r / max(p + r, 1e-12)
    if metric == "false_alarm_rate":
        return fp / max(fp + tn, 1)
    raise ValueError(f"Unsupported prediction metric: {metric}")


def paired_bootstrap_predictions(
    a_pred,
    b_pred,
    labels,
    *,
    metric: str = "f1",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    """Bootstrap the paired difference a-b using fixed test predictions."""
    a_pred = np.asarray(a_pred, dtype=int)
    b_pred = np.asarray(b_pred, dtype=int)
    labels = np.asarray(labels, dtype=int)
    if not (len(a_pred) == len(b_pred) == len(labels)):
        raise ValueError("Prediction and label arrays must have equal length")
    n = len(labels)
    if n < 2:
        return {"n": n, "metric": metric, "difference": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    point = _metric_from_predictions(a_pred, labels, metric) - _metric_from_predictions(b_pred, labels, metric)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diffs[i] = (
            _metric_from_predictions(a_pred[idx], labels[idx], metric)
            - _metric_from_predictions(b_pred[idx], labels[idx], metric)
        )
    return {
        "n": n,
        "metric": metric,
        "difference": float(point),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "n_bootstrap": int(n_bootstrap),
    }


def paired_bootstrap_ranking(
    a_scores,
    b_scores,
    labels,
    *,
    metric: str = "pr_auc",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    """Bootstrap paired ranking-metric differences without threshold tuning."""
    a_scores = np.asarray(a_scores, dtype=float)
    b_scores = np.asarray(b_scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    mask = np.isfinite(a_scores) & np.isfinite(b_scores) & np.isfinite(labels)
    a_scores, b_scores, labels = a_scores[mask], b_scores[mask], labels[mask]
    if len(np.unique(labels)) < 2:
        return {"n": int(len(labels)), "metric": metric, "difference": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    def value(a, y):
        if metric == "pr_auc":
            return float(average_precision_score(y, a))
        if metric == "roc_auc":
            return float(roc_auc_score(y, a))
        raise ValueError(metric)

    n = len(labels)
    point = value(a_scores, labels) - value(b_scores, labels)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y = labels[idx]
        if len(np.unique(y)) < 2:
            continue
        try:
            diffs.append(value(a_scores[idx], y) - value(b_scores[idx], y))
        except Exception:
            continue
    if not diffs:
        return {"n": n, "metric": metric, "difference": float(point), "ci_low": float("nan"), "ci_high": float("nan")}
    return {
        "n": n,
        "metric": metric,
        "difference": float(point),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "n_bootstrap": int(len(diffs)),
    }

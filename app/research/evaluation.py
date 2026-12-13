"""Common evaluation utilities for traditional and learned models."""
from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def chronological_split(n: int, train_fraction: float, validation_fraction: float):
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0 < train_fraction < 1):
        raise ValueError("train_fraction must be between 0 and 1")
    if not (0 <= validation_fraction < 1):
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be < 1")
    n_train = int(n * train_fraction)
    n_val = int(n * validation_fraction)
    if n_train < 1 or n_val < 1 or n - n_train - n_val < 1:
        raise ValueError("Split fractions produce an empty partition")
    train = np.arange(0, n_train)
    val = np.arange(n_train, n_train + n_val)
    test = np.arange(n_train + n_val, n)
    return train, val, test


def choose_threshold(scores, quantile: float = 0.95) -> float:
    scores = np.asarray(scores, dtype=float)
    finite = scores[np.isfinite(scores)]
    if not len(finite):
        return 0.5
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be strictly between 0 and 1")
    return float(np.quantile(finite, quantile))


def _classification_metrics(pred: np.ndarray, labels: np.ndarray) -> dict:
    unique = np.unique(labels)
    false_alarm_count = int(((pred == 1) & (labels == 0)).sum())
    negatives = int((labels == 0).sum())
    out = {
        "n": int(len(labels)),
        "positives": int(labels.sum()),
        "negatives": negatives,
        "class_count": int(len(unique)),
        "false_alarm_count": false_alarm_count,
        "false_alarm_rate": float(false_alarm_count / max(1, negatives)),
        "status": "ok" if len(unique) == 2 else "insufficient_class_variation",
    }
    if len(unique) == 2:
        p, r, f1, _ = precision_recall_fscore_support(
            labels, pred, average="binary", zero_division=0
        )
        out.update({"precision": float(p), "recall": float(r), "f1": float(f1)})
    else:
        out.update({"precision": float("nan"), "recall": float("nan"), "f1": float("nan")})
    return out


def _ranking_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    if len(np.unique(labels)) != 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan")}
    try:
        pr_auc = float(average_precision_score(labels, scores))
    except Exception:
        pr_auc = float("nan")
    try:
        roc_auc = float(roc_auc_score(labels, scores))
    except Exception:
        roc_auc = float("nan")
    return {"pr_auc": pr_auc, "roc_auc": roc_auc}


def evaluate_scores(scores, labels, threshold: float | None = None) -> dict:
    scores = np.asarray(scores, dtype=float)
    # Cast labels to float first: casting NaN straight to int yields a huge
    # negative number that np.isfinite() can no longer detect.
    labels = np.asarray(labels, dtype=float)
    mask = np.isfinite(scores) & np.isfinite(labels)
    scores, labels = scores[mask], labels[mask].astype(int)
    if len(scores) == 0:
        return {"n": 0, "status": "no_finite_scores"}
    if threshold is None:
        threshold = choose_threshold(scores)
    pred = (scores >= threshold).astype(int)
    out = _classification_metrics(pred, labels)
    out["threshold"] = float(threshold)
    out.update(_ranking_metrics(scores, labels))
    return out


def evaluate_alerts(alerts, labels, scores=None) -> dict:
    alerts = np.asarray(alerts, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if scores is None:
        scores = np.asarray(alerts, dtype=float)
    else:
        scores = np.asarray(scores, dtype=float)
    mask = np.isfinite(alerts) & np.isfinite(labels) & np.isfinite(scores)
    alerts, labels, scores = alerts[mask].astype(int), labels[mask].astype(int), scores[mask]
    if len(alerts) == 0:
        return {"n": 0, "status": "no_finite_samples"}
    out = _classification_metrics(alerts, labels)
    out["threshold"] = None
    out["threshold_source"] = "native_detector_decision"
    out.update(_ranking_metrics(scores, labels))
    return out


def evaluate_anomaly_types(
    scores,
    labels,
    window_types: Iterable[Iterable[str]],
    split_idx: Iterable[int],
    *,
    threshold: float | None = None,
    alerts=None,
    exclude_other_types: bool = True,
) -> list[dict]:
    """Evaluate a model separately for each anomaly family.

    Each family is a one-vs-rest problem inside the chosen split. A window may
    carry more than one family if tolerance regions overlap.

    With ``exclude_other_types=True`` (default) the negatives for family F are
    only the *clean* windows (global label 0). Windows that are positive solely
    because of a different family are dropped from F's evaluation. Otherwise a
    correct alert on another family's injection is counted as a false alarm for
    F, which deflates per-family precision and inflates false-alarm rate.
    Set it to False to reproduce the previous behaviour.
    """
    split_idx = np.asarray(list(split_idx), dtype=int)
    window_types = [list(t) for t in window_types]
    all_types = sorted({t for types in window_types for t in types})
    rows: list[dict] = []
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)  # may contain NaN (unlabeled)
    alerts_arr = None if alerts is None else np.asarray(alerts, dtype=float)

    for anomaly_type in all_types:
        in_type = np.asarray([anomaly_type in window_types[i] for i in split_idx], dtype=bool)
        keep = np.ones(len(split_idx), dtype=bool)
        if exclude_other_types:
            clean = labels[split_idx] == 0
            keep = in_type | clean
        sel = split_idx[keep]
        y = in_type[keep].astype(int)
        s = scores[sel]
        if alerts_arr is None:
            metrics = evaluate_scores(s, y, threshold=threshold)
        else:
            metrics = evaluate_alerts(alerts_arr[sel], y, s)
        metrics["n_excluded_other_types"] = int((~keep).sum())
        rows.append({"anomaly_type": anomaly_type, **metrics})
    return rows


def evaluate_injection_delays(
    alerts: Iterable[int],
    injection_records: list[dict],
    split_idx: Iterable[int],
    tolerance: int,
) -> list[dict]:
    """Compute first-alert delay per injection within its causal/tolerance region.

    ``alerts`` may be provided in either of two valid forms:

    1. **Split-local alerts**: length equals ``len(split_idx)``. The entries are
       aligned positionally with the supplied global ``split_idx`` values.
    2. **Full-run alerts**: length is greater than ``max(split_idx)``. The entries
       are indexed directly by global window ID.

    Supporting both forms makes the evaluator robust to the traditional detector
    path (which naturally produces a full run) and learned-model paths (which may
    already be sliced to the test partition).
    """
    alerts = np.asarray(alerts, dtype=int)
    split_idx = np.asarray(list(split_idx), dtype=int)

    if split_idx.size == 0:
        return []

    max_split_idx = int(split_idx.max())

    if len(alerts) == len(split_idx):
        # Split-local alert vector: global window -> local position.
        global_to_local = {
            int(global_idx): local_idx
            for local_idx, global_idx in enumerate(split_idx)
        }

        def alert_at(global_window: int) -> int | None:
            local_idx = global_to_local.get(int(global_window))
            if local_idx is None:
                return None
            return int(alerts[local_idx])

    elif len(alerts) > max_split_idx:
        # Full-run alert vector: index directly by global window ID.
        test_membership = {int(x) for x in split_idx.tolist()}

        def alert_at(global_window: int) -> int | None:
            if int(global_window) not in test_membership:
                return None
            return int(alerts[int(global_window)])

    else:
        raise ValueError(
            "alerts are neither split-local nor long enough for global indexing: "
            f"got {len(alerts)} alerts for max split index {max_split_idx} "
            f"and {len(split_idx)} split indices"
        )

    split_membership = {int(x) for x in split_idx.tolist()}
    out: list[dict] = []
    for rec in injection_records:
        start = int(rec["start_window"])
        end = int(rec["end_window"])
        eval_end = end + int(tolerance)

        # Only test-window positions are eligible for the reported detection
        # delay. This prevents train/validation alerts from contributing to the
        # held-out test measurement.
        eligible_global = [
            window_idx
            for window_idx in range(start, eval_end + 1)
            if window_idx in split_membership
        ]

        first_global = None
        for window_idx in eligible_global:
            alert_value = alert_at(window_idx)
            if alert_value == 1:
                first_global = window_idx
                break

        out.append({
            "injection_id": rec.get("injection_id"),
            "anomaly_type": rec.get("anomaly_type"),
            "severity": rec.get("severity"),
            "target_window": rec.get("target_window"),
            "start_window": start,
            "end_window": end,
            "first_alert_window": first_global,
            "detected": first_global is not None,
            "delay_windows": None if first_global is None else int(first_global - start),
        })

    return out


def bootstrap_metric_difference(
    a_scores,
    b_scores,
    labels,
    metric: str = "f1",
    threshold_quantile: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    a_scores = np.asarray(a_scores, dtype=float)
    b_scores = np.asarray(b_scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    mask = np.isfinite(a_scores) & np.isfinite(b_scores) & np.isfinite(labels)
    a_scores, b_scores, labels = a_scores[mask], b_scores[mask], labels[mask]
    if len(labels) < 2:
        return {"metric": metric, "n": int(len(labels)), "estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    def metric_value(s, y):
        return evaluate_scores(s, y, choose_threshold(s, threshold_quantile)).get(metric, float("nan"))

    estimate = metric_value(a_scores, labels) - metric_value(b_scores, labels)
    vals = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(labels), size=len(labels))
        vals.append(metric_value(a_scores[idx], labels[idx]) - metric_value(b_scores[idx], labels[idx]))
    vals = np.asarray(vals, dtype=float)
    return {
        "metric": metric,
        "n": int(len(labels)),
        "estimate": float(estimate),
        "ci_low": float(np.nanpercentile(vals, 2.5)),
        "ci_high": float(np.nanpercentile(vals, 97.5)),
        "n_bootstrap": n_bootstrap,
    }

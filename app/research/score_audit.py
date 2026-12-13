"""Read-only diagnostics for score direction and threshold calibration.

The validation labels are used only to diagnose score orientation. This module
never flips or reorients a score automatically, and it does not inspect test
labels. Detector direction remains defined by each model's score contract.
"""
from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.metrics import roc_auc_score


def score_orientation_not_evaluated_row(
    *, status: str, reason: str, detector: str = "__run_level__",
) -> dict[str, Any]:
    """Describe why orientation was not evaluated without fabricating metrics.

    Used on runs without ground-truth labels (for example, a bounded integration
    smoke run). The explicit row keeps the required artifact contract intact
    without pretending that score direction was empirically evaluated.
    """
    return {
        "detector": str(detector),
        "declared_direction": "not_evaluated",
        "n_validation_finite": 0,
        "n_validation_clean": 0,
        "n_validation_anomalous": 0,
        "validation_median_clean_score": None,
        "validation_median_anomaly_score": None,
        "validation_roc_auc_declared_direction": None,
        "validation_roc_auc_reversed_diagnostic_only": None,
        "automatic_score_flip": False,
        "status": str(status),
        "reason": str(reason),
    }


def audit_score_orientation(
    scores,
    labels,
    indices,
    *,
    detector: str,
    declared_direction: str = "higher_is_more_anomalous",
) -> dict[str, Any]:
    raw_scores = np.asarray(scores, dtype=float)
    raw_labels = np.asarray(labels, dtype=float)
    idx = np.asarray(list(indices), dtype=int)
    if raw_scores.ndim != 1 or raw_labels.ndim != 1 or len(raw_scores) != len(raw_labels):
        raise ValueError("scores and labels must be one-dimensional and equal length")
    if len(idx) and (np.any(idx < 0) or np.any(idx >= len(raw_scores))):
        raise ValueError("validation indices fall outside score/label arrays")
    s = raw_scores[idx]
    y = raw_labels[idx]
    mask = np.isfinite(s) & np.isfinite(y) & np.isin(y, [0.0, 1.0])
    s, y = s[mask], y[mask].astype(int)
    row: dict[str, Any] = {
        "detector": str(detector),
        "declared_direction": str(declared_direction),
        "n_validation_finite": int(len(y)),
        "n_validation_clean": int(np.sum(y == 0)),
        "n_validation_anomalous": int(np.sum(y == 1)),
        "validation_median_clean_score": float(np.median(s[y == 0])) if np.any(y == 0) else None,
        "validation_median_anomaly_score": float(np.median(s[y == 1])) if np.any(y == 1) else None,
        "validation_roc_auc_declared_direction": None,
        "validation_roc_auc_reversed_diagnostic_only": None,
        "automatic_score_flip": False,
        "reason": None,
    }
    if len(np.unique(y)) < 2:
        row["status"] = "insufficient_validation_class_variation"
        return row
    if declared_direction == "higher_is_more_anomalous":
        auc = float(roc_auc_score(y, s))
        reverse_auc = float(roc_auc_score(y, -s))
    elif declared_direction == "lower_is_more_anomalous":
        auc = float(roc_auc_score(y, -s))
        reverse_auc = float(roc_auc_score(y, s))
    else:
        row["status"] = "unknown_declared_score_direction"
        return row
    row["validation_roc_auc_declared_direction"] = auc
    row["validation_roc_auc_reversed_diagnostic_only"] = reverse_auc
    if auc < 0.45 and reverse_auc > 0.55:
        row["status"] = "possible_score_orientation_or_model_failure"
    elif auc < 0.55 and reverse_auc < 0.55:
        row["status"] = "weak_validation_discrimination"
    else:
        row["status"] = "declared_direction_not_obviously_inverted"
    return row

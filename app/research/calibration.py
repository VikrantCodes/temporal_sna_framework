"""Validation-only threshold calibration with explicit operating constraints."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np


@dataclass
class CalibrationResult:
    threshold: float
    method: str
    objective: str
    validation_f1: float
    validation_precision: float
    validation_recall: float
    validation_false_alarm_rate: float
    n_validation: int
    candidate_count: int
    constraint_met: bool
    max_false_alarm_rate: float | None
    min_precision: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _metrics(pred: np.ndarray, labels: np.ndarray) -> tuple[float, float, float, float]:
    positives = labels == 1
    negatives = labels == 0
    tp = float(np.sum(pred[positives] == 1))
    fp = float(np.sum(pred[negatives] == 1))
    fn = float(np.sum(pred[positives] == 0))
    tn = float(np.sum(pred[negatives] == 0))
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    far = fp / max(tn + fp, 1.0)
    return precision, recall, f1, far


def select_validation_threshold(
    scores: Iterable[float],
    labels: Iterable[int],
    *,
    objective: str = "f1",
    candidate_quantiles: Iterable[float] = (0.50, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99, 0.995),
    max_false_alarm_rate: float | None = 0.20,
    min_precision: float | None = None,
) -> CalibrationResult:
    """Choose an operating point using validation only.

    Preference order:
      1. satisfy all configured constraints;
      2. maximize validation F1;
      3. maximize recall, then precision;
      4. minimize false-alarm rate;
      5. prefer the more conservative threshold.

    If no candidate satisfies the constraints, choose the minimum-FAR candidate
    and explicitly record constraint_met=False. The test split is never used.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)  # float first: NaN -> int is not detectable
    mask = np.isfinite(scores) & np.isfinite(labels)
    scores, labels = scores[mask], labels[mask].astype(int)

    if len(scores) == 0 or len(np.unique(labels)) < 2:
        raise ValueError("Validation calibration requires finite scores and both classes")
    if objective != "f1":
        raise ValueError(f"Unsupported calibration objective: {objective}")

    qs = sorted(set(float(q) for q in candidate_quantiles if 0.0 < float(q) < 1.0))
    if not qs:
        raise ValueError("candidate_quantiles must contain values strictly between 0 and 1")

    thresholds = [float(np.quantile(scores, q)) for q in qs]
    thresholds.extend([float(np.min(scores)), float(np.max(scores))])
    thresholds = sorted(set(thresholds))

    all_candidates: list[tuple[float, float, float, float, float]] = []
    constrained: list[tuple[float, float, float, float, float]] = []
    for threshold in thresholds:
        pred = (scores >= threshold).astype(int)
        precision, recall, f1, far = _metrics(pred, labels)
        candidate = (f1, precision, recall, far, threshold)
        all_candidates.append(candidate)
        if max_false_alarm_rate is not None and far > float(max_false_alarm_rate):
            continue
        if min_precision is not None and precision < float(min_precision):
            continue
        constrained.append(candidate)

    if constrained:
        best = max(constrained, key=lambda x: (x[0], x[2], x[1], -x[3], x[4]))
        method = "validation_f1_constrained"
        constraint_met = True
    else:
        # Never fall back to unconstrained F1. That can select a "flag everything"
        # threshold and invalidate the intended operating regime. Choose the
        # lowest-FAR candidate, then use F1/recall/precision as deterministic ties.
        best = max(all_candidates, key=lambda x: (-x[3], x[0], x[2], x[1], x[4]))
        method = "validation_min_far_constraint_infeasible"
        constraint_met = False

    f1, precision, recall, far, threshold = best
    return CalibrationResult(
        threshold=float(threshold),
        method=method,
        objective=objective,
        validation_f1=float(f1),
        validation_precision=float(precision),
        validation_recall=float(recall),
        validation_false_alarm_rate=float(far),
        n_validation=int(len(labels)),
        candidate_count=int(len(thresholds)),
        constraint_met=constraint_met,
        max_false_alarm_rate=None if max_false_alarm_rate is None else float(max_false_alarm_rate),
        min_precision=None if min_precision is None else float(min_precision),
    )

"""
Detection Metrics
=================
Computes Precision, Recall, F1, PR-AUC, FPR, False Alarms, Detection Delay.

Temporal matching:
    An alert is a True Positive if its window falls within
    [target_window − tolerance, target_window + tolerance]
    of any ground-truth injection.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

from experiments.baselines import BaselineResult
from experiments.injector import InjectionRecord


# ------------------------------------------------------------------
@dataclass
class DetectionMetrics:
    detector_name: str
    n_windows: int
    n_injections: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    false_alarm_rate: float
    false_alarm_count: int
    mean_detection_delay: float
    median_detection_delay: float
    pr_auc: float
    tolerance: int
    per_injection: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector_name": self.detector_name,
            "n_windows": self.n_windows,
            "n_injections": self.n_injections,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "false_alarm_rate": round(self.false_alarm_rate, 4),
            "false_alarm_count": self.false_alarm_count,
            "mean_detection_delay": round(self.mean_detection_delay, 3),
            "median_detection_delay": round(self.median_detection_delay, 3),
            "pr_auc": round(self.pr_auc, 4),
            "tolerance": self.tolerance,
            "per_injection": self.per_injection,
        }


# ------------------------------------------------------------------
def _pr_auc(scores: list[float], labels: list[int]) -> float:
    """Approximate PR-AUC by sweeping thresholds."""
    if not scores or not labels:
        return 0.0
    if sum(labels) == 0:
        return 0.0

    thresholds = sorted(set(scores), reverse=True)
    points: list[tuple[float, float]] = []

    for thr in thresholds:
        tp = fp = fn = 0
        for s, y in zip(scores, labels):
            pred = 1 if s >= thr else 0
            if pred == 1 and y == 1:
                tp += 1
            elif pred == 1 and y == 0:
                fp += 1
            elif pred == 0 and y == 1:
                fn += 1
        p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        points.append((r, p))

    points.sort(key=lambda x: x[0])
    area = 0.0
    prev_r, prev_p = 0.0, 1.0
    for r, p in points:
        area += (r - prev_r) * (p + prev_p) / 2.0
        prev_r, prev_p = r, p
    return max(0.0, min(area, 1.0))


# ------------------------------------------------------------------
def compute_detection_metrics(
    detector_name: str,
    results: list[BaselineResult],
    injections: list[InjectionRecord],
    tolerance: int = 2,
    total_windows: int | None = None,
) -> DetectionMetrics:
    """Compute detection metrics for a single baseline detector."""

    if not results:
        return DetectionMetrics(
            detector_name=detector_name,
            n_windows=0, n_injections=len(injections),
            true_positives=0, false_positives=0, false_negatives=len(injections),
            precision=0.0, recall=0.0, f1=0.0,
            false_alarm_rate=0.0, false_alarm_count=0,
            mean_detection_delay=0.0, median_detection_delay=0.0,
            pr_auc=0.0, tolerance=tolerance,
        )

    # Build lookup: window_id → is_anomaly
    alert_windows = sorted(
        r.window_id for r in results if r.is_anomaly
    )
    scores_by_window = {r.window_id: r.score for r in results}

    # Ground truth windows (±tolerance)
    gt_windows: set[int] = set()
    for inj in injections:
        for w in range(
            inj.target_window - tolerance,
            inj.target_window + tolerance + 1,
        ):
            gt_windows.add(w)

    # Map injection → alert status
    per_injection: list[dict[str, Any]] = []
    tp = fn = 0
    for inj in injections:
        alert_windows_within = [
            w for w in alert_windows
            if abs(w - inj.target_window) <= tolerance
        ]
        detected = len(alert_windows_within) > 0
        delay = None
        if detected:
            delay = min(abs(w - inj.target_window) for w in alert_windows_within)
            # signed delay: alert must be at or after target for meaningful TTD
            after = [w for w in alert_windows_within if w >= inj.target_window]
            delay = min(after) - inj.target_window if after else 0
            tp += 1
        else:
            fn += 1

        per_injection.append({
            "injection_id": inj.injection_id,
            "anomaly_type": inj.anomaly_type,
            "severity": inj.severity,
            "target_window": inj.target_window,
            "detected": detected,
            "detection_delay": delay,
        })

    # False positives: alerts outside any ground-truth window
    fp = sum(1 for w in alert_windows if w not in gt_windows)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    n_windows = total_windows if total_windows is not None else len(results)
    non_gt_windows = max(1, n_windows - len(gt_windows))
    false_alarm_rate = fp / non_gt_windows

    delays = [pi["detection_delay"] for pi in per_injection if pi["detection_delay"] is not None]
    mean_delay = sum(delays) / len(delays) if delays else 0.0
    delays_sorted = sorted(delays)
    median_delay = (
        delays_sorted[len(delays_sorted) // 2] if delays_sorted else 0.0
    )

    # PR-AUC: continuous scores with binary labels (windows with injections)
    all_window_ids = sorted(scores_by_window.keys())
    scores = [scores_by_window[w] for w in all_window_ids]
    labels = [1 if w in gt_windows else 0 for w in all_window_ids]
    auc = _pr_auc(scores, labels)

    return DetectionMetrics(
        detector_name=detector_name,
        n_windows=n_windows,
        n_injections=len(injections),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        false_alarm_rate=false_alarm_rate,
        false_alarm_count=fp,
        mean_detection_delay=mean_delay,
        median_detection_delay=median_delay,
        pr_auc=auc,
        tolerance=tolerance,
        per_injection=per_injection,
    )
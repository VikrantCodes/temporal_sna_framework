"""
Tier 2 Metrics
==============
Extends pilot threshold evaluation with:
    - multi-window ground-truth intervals (for TEMPORAL_DRIFT)
    - pre_event_alert diagnostic
    - fusion retention

Frozen rules:
    - peak_score, baseline_score, score_delta are threshold-independent
    - GT interval = [start − 2, end + 2]
    - delay = first_TP_window − anomaly_start_window
    - pre_event_alert = first_TP_window < anomaly_start_window
"""

from __future__ import annotations

from dataclasses import dataclass


# ------------------------------------------------------------------
@dataclass
class ScoreMetrics:
    peak_score: float
    baseline_score: float
    score_delta: float

    def to_dict(self) -> dict:
        return {
            "peak_score": round(self.peak_score, 6),
            "baseline_score": round(self.baseline_score, 6),
            "score_delta": round(self.score_delta, 6),
        }


def compute_score_metrics(
    scores_by_window: dict[int, float],
    gt_start: int,
    gt_end: int,
    tolerance: int = 2,
    baseline_lookback: int = 10,
    baseline_gap: int = 3,
) -> ScoreMetrics:
    if not scores_by_window:
        return ScoreMetrics(0.0, 0.0, 0.0)

    lo = gt_start - tolerance
    hi = gt_end + tolerance
    peak = max(
        (scores_by_window.get(w, 0.0) for w in range(lo, hi + 1)),
        default=0.0,
    )

    baseline_windows = [
        w for w in range(gt_start - baseline_lookback, gt_start - baseline_gap)
        if w in scores_by_window
    ]
    baseline = (
        sum(scores_by_window[w] for w in baseline_windows) / len(baseline_windows)
        if baseline_windows else 0.0
    )

    return ScoreMetrics(peak, baseline, peak - baseline)


# ------------------------------------------------------------------
@dataclass
class DetectionMetrics:
    threshold: float
    detected: bool
    detection_delay: int | None
    pre_event_alert: bool
    peak_score: float
    baseline_score: float
    score_delta: float
    false_alarm_count: int
    false_alarm_rate: float
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    pr_auc: float

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "detected": self.detected,
            "detection_delay": self.detection_delay,
            "pre_event_alert": self.pre_event_alert,
            "peak_score": round(self.peak_score, 6),
            "baseline_score": round(self.baseline_score, 6),
            "score_delta": round(self.score_delta, 6),
            "false_alarm_count": self.false_alarm_count,
            "false_alarm_rate": round(self.false_alarm_rate, 6),
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
            "pr_auc": round(self.pr_auc, 6),
        }


def _pr_auc(scores: list[float], labels: list[int]) -> float:
    if not scores or not labels or sum(labels) == 0:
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
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        points.append((r, p))
    points.sort(key=lambda x: x[0])
    area = 0.0
    prev_r, prev_p = 0.0, 1.0
    for r, p in points:
        area += (r - prev_r) * (p + prev_p) / 2.0
        prev_r, prev_p = r, p
    return max(0.0, min(area, 1.0))


def evaluate_at_threshold(
    scores_by_window: dict[int, float],
    threshold: float,
    gt_start: int,
    gt_end: int,
    tolerance: int = 2,
    score_metrics: ScoreMetrics | None = None,
) -> DetectionMetrics:
    if score_metrics is None:
        score_metrics = compute_score_metrics(
            scores_by_window, gt_start, gt_end, tolerance
        )

    lo = gt_start - tolerance
    hi = gt_end + tolerance
    gt_set = set(range(lo, hi + 1))

    alerts = sorted(w for w, s in scores_by_window.items() if s >= threshold)
    true_alerts = [w for w in alerts if w in gt_set]
    false_alerts = [w for w in alerts if w not in gt_set]

    detected = len(true_alerts) > 0
    first_true = true_alerts[0] if true_alerts else None
    delay = (first_true - gt_start) if detected else None
    pre_event = bool(detected and first_true is not None and first_true < gt_start)

    non_gt = max(1, len(scores_by_window) - len(gt_set))
    fa_rate = len(false_alerts) / non_gt

    tp = 1 if detected else 0
    fn = 0 if detected else 1
    fp = len(false_alerts)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    window_ids = sorted(scores_by_window.keys())
    score_list = [scores_by_window[w] for w in window_ids]
    label_list = [1 if w in gt_set else 0 for w in window_ids]
    auc = _pr_auc(score_list, label_list)

    return DetectionMetrics(
        threshold=threshold,
        detected=detected,
        detection_delay=delay,
        pre_event_alert=pre_event,
        peak_score=score_metrics.peak_score,
        baseline_score=score_metrics.baseline_score,
        score_delta=score_metrics.score_delta,
        false_alarm_count=fp,
        false_alarm_rate=fa_rate,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        pr_auc=auc,
    )


def evaluate_all_thresholds(
    scores_by_window: dict[int, float],
    thresholds: list[float],
    gt_start: int,
    gt_end: int,
    tolerance: int = 2,
) -> list[DetectionMetrics]:
    sm = compute_score_metrics(scores_by_window, gt_start, gt_end, tolerance)
    return [
        evaluate_at_threshold(scores_by_window, thr, gt_start, gt_end, tolerance, sm)
        for thr in thresholds
    ]


# ------------------------------------------------------------------
@dataclass
class FusionRetention:
    fusion_peak: float
    component_peak: float
    retention_ratio: float
    loss: float

    def to_dict(self) -> dict:
        return {
            "fusion_peak": round(self.fusion_peak, 6),
            "component_peak": round(self.component_peak, 6),
            "retention_ratio": round(self.retention_ratio, 6),
            "loss": round(self.loss, 6),
        }


def compute_fusion_retention(
    zscore_scores: dict[int, float],
    ewma_scores: dict[int, float],
    fusion_scores: dict[int, float],
    gt_start: int,
    gt_end: int,
    tolerance: int = 2,
) -> FusionRetention:
    sm_z = compute_score_metrics(zscore_scores, gt_start, gt_end, tolerance)
    sm_e = compute_score_metrics(ewma_scores, gt_start, gt_end, tolerance)
    sm_f = compute_score_metrics(fusion_scores, gt_start, gt_end, tolerance)

    component_peak = max(sm_z.peak_score, sm_e.peak_score)
    fusion_peak = sm_f.peak_score
    eps = 1e-6

    return FusionRetention(
        fusion_peak=fusion_peak,
        component_peak=component_peak,
        retention_ratio=fusion_peak / max(component_peak, eps),
        loss=component_peak - fusion_peak,
    )
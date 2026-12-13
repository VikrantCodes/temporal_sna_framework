"""Descriptive aggregation of standardized detector evidence.

This is not a replacement for the frozen Z-score/EWMA fusion. It is a new
research-only aggregation over ``DetectorEvidence`` and only averages scores
that are explicitly marked comparable by their producers.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Iterable, Mapping

import numpy as np

from app.research.evidence import DetectorEvidence


@dataclass(frozen=True)
class EvidenceFusionResult:
    window_id: int
    available_detector_count: int
    missing_detector_count: int
    score_detector_count: int
    decision_detector_count: int
    comparable_score_mean: float | None
    comparable_score_std: float | None
    alert_rate: float | None
    decision_agreement: float | None
    decision_disagreement: float | None
    mean_detector_confidence: float | None
    comparable_model_names: tuple[str, ...]
    alerted_model_names: tuple[str, ...]
    uncalibrated_score_count: int

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["comparable_model_names"] = list(self.comparable_model_names)
        payload["alerted_model_names"] = list(self.alerted_model_names)
        return payload


class EvidenceFusion:
    """Summarize agreement and comparable scores without hiding missing data."""

    def __init__(self, model_weights: Mapping[str, float] | None = None):
        self.model_weights = {str(k): float(v) for k, v in (model_weights or {}).items()}
        if any((not math.isfinite(v) or v < 0) for v in self.model_weights.values()):
            raise ValueError("model weights must be finite and non-negative")

    def combine(self, evidence: Iterable[DetectorEvidence], *, window_id: int | None = None) -> EvidenceFusionResult:
        rows = list(evidence)
        if window_id is None:
            ids = {row.window_id for row in rows}
            if len(ids) > 1:
                raise ValueError("evidence for multiple windows cannot be fused together")
            resolved_window = next(iter(ids), -1)
        else:
            resolved_window = int(window_id)
            wrong = [row.model_name for row in rows if row.window_id != resolved_window]
            if wrong:
                raise ValueError(f"evidence window_id mismatch for models: {wrong}")

        available = [row for row in rows if row.available]
        missing_count = len(rows) - len(available)
        decisions = [row for row in available if row.decision is not None]
        alerts = [row for row in decisions if row.decision is True]
        scores = [row for row in available if row.score_comparable and row.normalized_score is not None]
        uncalibrated = [row for row in available if row.normalized_score is not None and not row.score_comparable]

        # Balance by detector family by default. Otherwise the three traditional
        # evidence streams (Z-score, EWMA and fusion) would count as three votes
        # against one each from DL/GNN, and two votes from ML. Configured model
        # weights act as relative multipliers after this family balancing.
        score_family_counts: dict[str, int] = {}
        for row in scores:
            score_family_counts[row.family] = score_family_counts.get(row.family, 0) + 1
        weighted_values: list[tuple[float, float]] = []
        for row in scores:
            multiplier = self.model_weights.get(row.model_name, 1.0)
            weight = multiplier / max(score_family_counts.get(row.family, 1), 1)
            if weight > 0:
                weighted_values.append((float(row.normalized_score), weight))
        if weighted_values:
            val = np.asarray([x for x, _ in weighted_values], dtype=float)
            weights = np.asarray([w for _, w in weighted_values], dtype=float)
            mean_score = float(np.average(val, weights=weights))
            # Report dispersion around the weighted mean, not a confidence interval.
            std_score = float(np.sqrt(np.average((val - mean_score) ** 2, weights=weights)))
        else:
            mean_score = None
            std_score = None

        if decisions:
            decision_family_counts: dict[str, int] = {}
            for row in decisions:
                decision_family_counts[row.family] = decision_family_counts.get(row.family, 0) + 1
            total_weight = 0.0
            alert_weight = 0.0
            for row in decisions:
                multiplier = self.model_weights.get(row.model_name, 1.0)
                weight = multiplier / max(decision_family_counts.get(row.family, 1), 1)
                if weight <= 0:
                    continue
                total_weight += weight
                if row.decision:
                    alert_weight += weight
            if total_weight > 0:
                alert_rate = alert_weight / total_weight
                agreement = max(alert_weight, total_weight - alert_weight) / total_weight
                disagreement = 1.0 - agreement
            else:
                alert_rate = agreement = disagreement = None
        else:
            alert_rate = agreement = disagreement = None

        confidences = [float(row.confidence) for row in available if row.confidence is not None]
        return EvidenceFusionResult(
            window_id=resolved_window,
            available_detector_count=len(available),
            missing_detector_count=missing_count,
            score_detector_count=len(scores),
            decision_detector_count=len(decisions),
            comparable_score_mean=mean_score,
            comparable_score_std=std_score,
            alert_rate=alert_rate,
            decision_agreement=agreement,
            decision_disagreement=disagreement,
            mean_detector_confidence=float(np.mean(confidences)) if confidences else None,
            comparable_model_names=tuple(sorted(row.model_name for row in scores)),
            alerted_model_names=tuple(sorted(row.model_name for row in alerts)),
            uncalibrated_score_count=len(uncalibrated),
        )

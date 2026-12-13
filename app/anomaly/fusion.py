"""
Anomaly Fusion
==============
Combines detector results into one score + structured AnomalyEvent.

Handles the all-warm-up case by emitting a warm-up event (score=0, risk=low).
"""

from __future__ import annotations

import uuid

from app.anomaly.base import DetectorResult
from app.anomaly.event import AnomalyEvent, VALID_LEVELS, VALID_RISKS
from app.features.feature_vector import FeatureVector


DEFAULT_WEIGHTS = {
    "zscore": 0.30,
    "ewma": 0.30,
    "isolation_forest": 0.40,
}


def classify_level(result: DetectorResult) -> str:
    feats = {f["feature"] for f in result.top_features}
    if any(k.startswith("delta_") or k.startswith("z_") for k in feats):
        return "network"
    if result.details.get("per_feature"):
        return "network"
    return "network"


def classify_risk(score: float, is_anomaly: bool) -> str:
    if not is_anomaly:
        return "low"
    if score >= 0.9:
        return "critical"
    if score >= 0.75:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


def fuse(
    fv: FeatureVector,
    results: list[DetectorResult],
    weights: dict[str, float] | None = None,
) -> AnomalyEvent:
    weights = weights or DEFAULT_WEIGHTS

    ready = [r for r in results if r.ready]

    # --- all-warm-up case ---
    if not ready:
        return AnomalyEvent(
            anomaly_id=uuid.uuid4().hex[:12],
            window_id=fv.window_id,
            start_time=fv.start_time,
            end_time=fv.end_time,
            sources=[],
            score=0.0,
            level="network",
            risk="low",
            top_features=[],
            affected_nodes=[],
            affected_communities=[],
            details={
                "phase": "warmup",
                "per_detector": {
                    r.detector_name: {
                        "score": round(r.score, 4),
                        "is_anomaly": r.is_anomaly,
                        "ready": r.ready,
                    }
                    for r in results
                },
                "weighted_score": 0.0,
            },
        )

    # --- weighted combination (only ready detectors) ---
    num = 0.0
    den = 0.0
    for r in ready:
        w = float(weights.get(r.detector_name, 0.25))
        num += w * r.score
        den += w
    combined_score = num / den if den > 0 else 0.0

    any_anom = any(r.is_anomaly for r in ready)

    all_features: list[dict] = []
    for r in ready:
        for f in r.top_features:
            all_features.append({"source": r.detector_name, **f})

    level = "network"
    if any_anom:
        level_votes = [classify_level(r) for r in ready if r.is_anomaly]
        if level_votes and all(v in VALID_LEVELS for v in level_votes):
            level = level_votes[0]

    risk = classify_risk(combined_score, any_anom)
    if risk not in VALID_RISKS:
        risk = "low"

    return AnomalyEvent(
        anomaly_id=uuid.uuid4().hex[:12],
        window_id=fv.window_id,
        start_time=fv.start_time,
        end_time=fv.end_time,
        sources=[r.detector_name for r in ready],
        score=float(combined_score),
        level=level,
        risk=risk,
        top_features=all_features[:10],
        affected_nodes=[],
        affected_communities=[],
        details={
            "phase": "online",
            "per_detector": {
                r.detector_name: {
                    "score": round(r.score, 4),
                    "is_anomaly": r.is_anomaly,
                    "ready": r.ready,
                }
                for r in results
            },
            "weighted_score": round(combined_score, 6),
        },
    )
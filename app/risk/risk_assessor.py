"""
Risk Assessor
=============
Converts an AnomalyEvent into a structured RiskAssessment.

Risk is NOT the same as anomaly score:
    - score         : how unusual is this window?
    - risk          : how damaging would this be if real?

Risk factors:
    - anomaly magnitude          (score)
    - persistence                (how many recent windows also flagged)
    - number of sources          (multi-detector agreement)
    - severity of top features   (z-score magnitudes)
    - optional context           (e.g. high sentiment shift => higher risk)

Output levels: low | medium | high | critical
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any

from app.anomaly.event import AnomalyEvent


@dataclass
class RiskAssessment:
    window_id: int
    anomaly_id: str
    start_time: datetime
    end_time: datetime
    anomaly_score: float
    risk_score: float                        # in [0, 1]
    risk_level: str                          # low | medium | high | critical
    persistence: int                         # consecutive recent flagged windows
    n_sources: int
    factors: dict[str, float] = field(default_factory=dict)
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "anomaly_id": self.anomaly_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "anomaly_score": round(self.anomaly_score, 6),
            "risk_score": round(self.risk_score, 6),
            "risk_level": self.risk_level,
            "persistence": self.persistence,
            "n_sources": self.n_sources,
            "factors": {k: round(v, 4) for k, v in self.factors.items()},
            "explanation": self.explanation,
        }


class RiskAssessor:
    """
    Streaming risk assessor.

    Config (settings.yaml -> risk):
        weights:
            magnitude   : float
            persistence : float
            sources     : float
            peak_z      : float
        thresholds:
            low         : float   # risk >= low -> "low"
            medium      : float
            high        : float
            critical    : float
        persistence_window : int
    """

    DEFAULT_WEIGHTS = {
        "magnitude": 0.45,
        "persistence": 0.20,
        "sources": 0.15,
        "peak_z": 0.20,
    }

    DEFAULT_THRESHOLDS = {
        "medium": 0.35,
        "high": 0.60,
        "critical": 0.80,
    }

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.weights = {**self.DEFAULT_WEIGHTS, **config.get("weights", {})}
        self.thresholds = {**self.DEFAULT_THRESHOLDS, **config.get("thresholds", {})}
        self.persistence_window = int(config.get("persistence_window", 5))

        # Track recent flagged windows for persistence
        self._recent: deque[bool] = deque(maxlen=self.persistence_window)

    # ------------------------------------------------------------------
    @staticmethod
    def _peak_z(event: AnomalyEvent) -> float:
        """Highest |z| among top_features, normalized to [0,1]."""
        best = 0.0
        for f in event.top_features:
            z = f.get("z")
            if z is None:
                continue
            best = max(best, abs(float(z)))
        # normalize: |z| = 3 -> 0.5, |z| = 6 -> 1.0
        return min(best / 6.0, 1.0)

    # ------------------------------------------------------------------
    def _level_from_score(self, score: float) -> str:
        if score >= self.thresholds["critical"]:
            return "critical"
        if score >= self.thresholds["high"]:
            return "high"
        if score >= self.thresholds["medium"]:
            return "medium"
        return "low"

    # ------------------------------------------------------------------
    def assess(self, event: AnomalyEvent) -> RiskAssessment:
        # --- factor 1: magnitude ---
        magnitude = max(0.0, min(event.score, 1.0))

        # --- factor 2: persistence ---
        self._recent.append(event.score > 0.4)
        persistence_count = sum(1 for x in self._recent if x)
        persistence = persistence_count / max(1, len(self._recent))

        # --- factor 3: sources ---
        n_sources = len(event.sources)
        sources = min(n_sources / 3.0, 1.0)

        # --- factor 4: peak z ---
        peak_z = self._peak_z(event)

        w = self.weights
        risk_score = (
            w["magnitude"] * magnitude
            + w["persistence"] * persistence
            + w["sources"] * sources
            + w["peak_z"] * peak_z
        )
        risk_score = max(0.0, min(risk_score, 1.0))
        risk_level = self._level_from_score(risk_score)

        # --- explanation ---
        parts = [
            f"score={magnitude:.2f}",
            f"persist={persistence_count}/{len(self._recent)}",
            f"sources={n_sources}",
            f"peak_z={peak_z:.2f}",
        ]
        explanation = (
            f"Risk {risk_level.upper()} "
            f"(risk_score={risk_score:.3f}) from " + ", ".join(parts)
        )

        return RiskAssessment(
            window_id=event.window_id,
            anomaly_id=event.anomaly_id,
            start_time=event.start_time,
            end_time=event.end_time,
            anomaly_score=event.score,
            risk_score=risk_score,
            risk_level=risk_level,
            persistence=persistence_count,
            n_sources=n_sources,
            factors={
                "magnitude": magnitude,
                "persistence": persistence,
                "sources": sources,
                "peak_z": peak_z,
            },
            explanation=explanation,
        )
"""
EWMA + CUSUM Detector — warm-up gated, snapshot-capable.
"""

from __future__ import annotations

import copy
import math

from app.anomaly.base import BaseDetector, DetectorResult
from app.features.feature_vector import FeatureVector


DEFAULT_WATCHED = [
    "net_density",
    "net_avg_degree",
    "net_avg_clustering",
    "net_modularity",
    "net_num_communities",
    "net_giant_component_ratio",
]


class EWMAState:
    __slots__ = ("ewma", "ewma_dev", "cusum_pos", "cusum_neg", "n")

    def __init__(self):
        self.ewma: float | None = None
        self.ewma_dev: float = 0.0
        self.cusum_pos: float = 0.0
        self.cusum_neg: float = 0.0
        self.n: int = 0

    def clone(self) -> "EWMAState":
        s = EWMAState()
        s.ewma = self.ewma
        s.ewma_dev = self.ewma_dev
        s.cusum_pos = self.cusum_pos
        s.cusum_neg = self.cusum_neg
        s.n = self.n
        return s


class EWMADetector(BaseDetector):
    name = "ewma"

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.alpha = float(self.config.get("alpha", 0.3))
        self.beta = float(self.config.get("beta", 0.3))
        self.cusum_k = float(self.config.get("cusum_k", 0.5))
        self.cusum_h = float(self.config.get("cusum_h", 5.0))
        self.watched = list(self.config.get("watched_features", DEFAULT_WATCHED))
        self.score_cap = float(self.config.get("score_cap", 5.0))
        self.min_history_windows = int(self.config.get("min_history_windows", 22))
        self._n_windows = 0
        self._state: dict[str, EWMAState] = {}

    # ------------------------------------------------------------------
    def snapshot_state(self) -> dict:
        return {
            "n_windows": self._n_windows,
            "state": {k: v.clone() for k, v in self._state.items()},
        }

    def restore_state(self, snapshot: dict) -> None:
        if snapshot is None:
            return
        self._n_windows = int(snapshot.get("n_windows", 0))
        self._state = {k: v.clone() for k, v in snapshot.get("state", {}).items()}

    # ------------------------------------------------------------------
    def _get_state(self, name: str) -> EWMAState:
        if name not in self._state:
            self._state[name] = EWMAState()
        return self._state[name]

    # ------------------------------------------------------------------
    def update(self, fv: FeatureVector) -> DetectorResult:
        self._n_windows += 1
        in_warmup = self._n_windows <= self.min_history_windows

        contributions: list[tuple[str, float]] = []
        details: dict[str, dict] = {}

        for name in self.watched:
            value = fv.scalars.get(name)
            if value is None:
                continue
            if math.isnan(value) or math.isinf(value):
                continue

            s = self._get_state(name)

            if s.ewma is None:
                s.ewma = value
                s.n = 1
                continue

            prev_mean = s.ewma
            s.ewma = self.alpha * value + (1.0 - self.alpha) * s.ewma

            dev = abs(value - prev_mean)
            s.ewma_dev = self.beta * dev + (1.0 - self.beta) * s.ewma_dev
            s.n += 1

            if s.ewma_dev > 1e-9:
                std_dev = value - prev_mean
                s.cusum_pos = max(
                    0.0, s.cusum_pos + std_dev / s.ewma_dev - self.cusum_k
                )
                s.cusum_neg = max(
                    0.0, s.cusum_neg - std_dev / s.ewma_dev - self.cusum_k
                )

            cusum_mag = max(s.cusum_pos, s.cusum_neg)
            cusum_score = min(cusum_mag / self.cusum_h, 1.0)

            contributions.append((name, cusum_score))
            details[name] = {
                "ewma": round(s.ewma, 6),
                "ewma_dev": round(s.ewma_dev, 6),
                "cusum_pos": round(s.cusum_pos, 4),
                "cusum_neg": round(s.cusum_neg, 4),
                "cusum_score": round(cusum_score, 4),
            }

        if in_warmup:
            return DetectorResult(
                detector_name=self.name,
                score=0.0,
                is_anomaly=False,
                ready=False,
                details={
                    "phase": "warmup",
                    "n_windows": self._n_windows,
                    "min_history_windows": self.min_history_windows,
                },
            )

        if not contributions:
            return DetectorResult(
                detector_name=self.name,
                score=0.0,
                is_anomaly=False,
                ready=False,
                details={"reason": "warming_up", "n_windows": self._n_windows},
            )

        peak = max(c[1] for c in contributions)
        mean = sum(c[1] for c in contributions) / len(contributions)
        score = min(0.7 * peak + 0.3 * mean, 1.0)
        is_anom = peak >= 0.8

        top = sorted(contributions, key=lambda x: x[1], reverse=True)[:5]
        return DetectorResult(
            detector_name=self.name,
            score=float(score),
            is_anomaly=bool(is_anom),
            top_features=[{"feature": n, "cusum_score": round(v, 4)} for n, v in top],
            details={"phase": "online", "per_feature": details, "n_windows": self._n_windows},
        )
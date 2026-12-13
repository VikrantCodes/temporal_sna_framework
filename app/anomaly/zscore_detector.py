"""
Z-score Detector — warm-up gated, snapshot-capable.
"""

from __future__ import annotations

import math

from app.anomaly.base import BaseDetector, DetectorResult
from app.features.feature_vector import FeatureVector


class ZScoreDetector(BaseDetector):
    name = "zscore"

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.z_threshold = float(self.config.get("z_threshold", 3.0))
        self.top_k = int(self.config.get("top_k", 5))
        self.score_cap = float(self.config.get("score_cap", 6.0))
        self.ignore = set(self.config.get("ignore_features", []))
        self.min_history_windows = int(self.config.get("min_history_windows", 22))
        self._n_windows = 0

    # ------------------------------------------------------------------
    def snapshot_state(self) -> dict:
        return {"n_windows": self._n_windows}

    def restore_state(self, state: dict) -> None:
        if state is None:
            return
        self._n_windows = int(state.get("n_windows", 0))

    # ------------------------------------------------------------------
    def update(self, fv: FeatureVector) -> DetectorResult:
        self._n_windows += 1

        if self._n_windows <= self.min_history_windows:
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

        z_items: list[tuple[str, float]] = []
        for name, value in fv.scalars.items():
            if not name.startswith("z_"):
                continue
            base = name[2:]
            if base in self.ignore:
                continue
            if math.isnan(value) or math.isinf(value):
                continue
            z_items.append((base, abs(value)))

        if not z_items:
            return DetectorResult(
                detector_name=self.name,
                score=0.0,
                is_anomaly=False,
                ready=False,
                details={"reason": "no_z_features", "n_windows": self._n_windows},
            )

        z_items.sort(key=lambda x: x[1], reverse=True)
        top = z_items[: self.top_k]
        peak = top[0][1]
        score = min(peak / self.score_cap, 1.0)
        is_anom = peak >= self.z_threshold

        return DetectorResult(
            detector_name=self.name,
            score=float(score),
            is_anomaly=bool(is_anom),
            top_features=[{"feature": n, "z": round(z, 4)} for n, z in top],
            details={
                "phase": "online",
                "peak_z": round(peak, 4),
                "threshold": self.z_threshold,
                "n_features": len(z_items),
                "n_windows": self._n_windows,
            },
        )
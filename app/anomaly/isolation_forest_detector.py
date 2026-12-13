"""
Isolation Forest Detector — DISABLED in dev mode. Supports snapshot/restore.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.anomaly.base import BaseDetector, DetectorResult
from app.features.feature_vector import FeatureVector


DEFAULT_PREFIXES = ["net_", "delta_"]


class IsolationForestDetector(BaseDetector):
    name = "isolation_forest"

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.prefixes = list(self.config.get("feature_prefixes", DEFAULT_PREFIXES))
        self.warmup_windows = int(self.config.get("warmup_windows", 8))
        self.contamination = self.config.get("contamination", "auto")
        self.n_estimators = int(self.config.get("n_estimators", 100))
        self.random_state = int(self.config.get("random_state", 42))
        self.min_history_windows = int(self.config.get("min_history_windows", 22))
        self._n_windows = 0
        self._model = None
        self._scaler = None
        self._feature_names: list[str] = []
        self._buffer: list[list[float]] = []

    # ------------------------------------------------------------------
    def snapshot_state(self) -> dict:
        return {
            "n_windows": self._n_windows,
            "buffer_len": len(self._buffer),
        }

    def restore_state(self, state: dict) -> None:
        # Full model cloning is intentionally skipped in dev mode.
        # When IF is re-enabled, implement full state restore.
        return

    # ------------------------------------------------------------------
    def _matches(self, name: str) -> bool:
        return any(name.startswith(p) for p in self.prefixes)

    def _vectorize(self, fv: FeatureVector) -> list[float]:
        if not self._feature_names:
            self._feature_names = sorted(
                k for k in fv.scalars.keys() if self._matches(k)
            )
        return [float(fv.scalars.get(n, 0.0)) for n in self._feature_names]

    def _fit(self) -> None:
        X = np.array(self._buffer, dtype=float)
        if X.shape[0] < 4 or X.shape[1] == 0:
            return
        self._scaler = StandardScaler().fit(X)
        Xs = self._scaler.transform(X)
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._model.fit(Xs)

    # ------------------------------------------------------------------
    def update(self, fv: FeatureVector) -> DetectorResult:
        # --- DEV MODE: disabled ---
        if not self.enabled:
            return DetectorResult(
                detector_name=self.name,
                score=0.0,
                is_anomaly=False,
                ready=False,
                details={"phase": "disabled"},
            )

        self._n_windows += 1
        vec = self._vectorize(fv)

        if self._model is None:
            self._buffer.append(vec)
            if len(self._buffer) >= self.warmup_windows:
                self._fit()
            return DetectorResult(
                detector_name=self.name,
                score=0.0,
                is_anomaly=False,
                ready=False,
                details={"phase": "warmup", "buffered": len(self._buffer)},
            )

        if self._n_windows <= self.min_history_windows:
            return DetectorResult(
                detector_name=self.name,
                score=0.0,
                is_anomaly=False,
                ready=False,
                details={"phase": "warmup", "n_windows": self._n_windows},
            )

        if self._model is None or self._scaler is None:
            return DetectorResult(
                detector_name=self.name,
                score=0.0,
                is_anomaly=False,
                ready=False,
                details={"reason": "model_not_trained"},
            )

        x = np.array([vec], dtype=float)
        xs = self._scaler.transform(x)
        raw = float(self._model.decision_function(xs)[0])
        score = 1.0 / (1.0 + math.exp(5.0 * raw))
        score = max(0.0, min(1.0, (score - 0.5) * 2.0))
        pred = int(self._model.predict(xs)[0])
        is_anom = pred == -1

        return DetectorResult(
            detector_name=self.name,
            score=float(score),
            is_anomaly=bool(is_anom),
            top_features=[],
            details={"phase": "online", "raw_decision": round(raw, 6)},
        )
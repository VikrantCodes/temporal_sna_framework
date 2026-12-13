"""
Anomaly Engine
==============
- Skips disabled detectors.
- Exposes snapshot/restore and evaluate_with_state (for CF evaluation).
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Iterator

from app.anomaly.base import BaseDetector, DetectorResult
from app.anomaly.event import AnomalyEvent
from app.anomaly.zscore_detector import ZScoreDetector
from app.anomaly.ewma_detector import EWMADetector
from app.anomaly.isolation_forest_detector import IsolationForestDetector
from app.anomaly.fusion import fuse
from app.features.feature_vector import FeatureVector

logger = logging.getLogger(__name__)


class AnomalyEngine:
    def __init__(self, config: dict | None = None):
        config = config or {}
        detectors_cfg = dict(config.get("detectors", {}))
        global_warmup = int(config.get("min_history_windows", 22))

        for name in ("zscore", "ewma", "isolation_forest"):
            sub = dict(detectors_cfg.get(name, {}))
            sub.setdefault("min_history_windows", global_warmup)
            sub.setdefault("enabled", True)
            detectors_cfg[name] = sub

        self.fusion_weights = config.get("fusion", {}).get("weights", None)
        self.history_size = int(config.get("history_size", 500))

        all_detectors: list[BaseDetector] = [
            ZScoreDetector(detectors_cfg["zscore"]),
            EWMADetector(detectors_cfg["ewma"]),
            IsolationForestDetector(detectors_cfg["isolation_forest"]),
        ]
        self.detectors = [d for d in all_detectors if d.enabled]
        self._disabled_names = [
            d.name for d in all_detectors if not d.enabled
        ]
        logger.info(
            f"[AnomalyEngine] Active detectors: {[d.name for d in self.detectors]}"
            f" | disabled: {self._disabled_names}"
        )

        self._history: deque[AnomalyEvent] = deque(maxlen=self.history_size)
        self.n_process_calls = 0

    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        return {d.name: d.snapshot_state() for d in self.detectors}

    def restore(self, state: dict) -> None:
        for d in self.detectors:
            d.restore_state(state.get(d.name))

    # ------------------------------------------------------------------
    def process(self, fv: FeatureVector) -> AnomalyEvent:
        self.n_process_calls += 1
        results: list[DetectorResult] = []
        for det in self.detectors:
            try:
                r = det.update(fv)
            except Exception as e:
                logger.exception(f"[{det.name}] detector crashed: {e}")
                r = DetectorResult(
                    detector_name=det.name, score=0.0, is_anomaly=False,
                    ready=False, details={"error": str(e)},
                )
            results.append(r)

        event = fuse(fv, results, self.fusion_weights)
        self._history.append(event)
        return event

    # ------------------------------------------------------------------
    def evaluate_with_state(self, fv: FeatureVector, saved_state: dict) -> AnomalyEvent:
        """Evaluate fv using a saved state, then restore the current state."""
        current = self.snapshot()
        try:
            self.restore(saved_state)
            return self.process(fv)
        finally:
            self.restore(current)

    # ------------------------------------------------------------------
    def run(self, feature_stream: Iterator[FeatureVector]) -> Iterator[AnomalyEvent]:
        for fv in feature_stream:
            yield self.process(fv)

    def get_history(self) -> list[AnomalyEvent]:
        return list(self._history)

    def summary(self) -> dict:
        hist = list(self._history)
        if not hist:
            return {"n_events": 0}
        by_risk: dict[str, int] = {}
        for e in hist:
            by_risk[e.risk] = by_risk.get(e.risk, 0) + 1
        return {
            "n_events": len(hist),
            "by_risk": by_risk,
            "active_detectors": [d.name for d in self.detectors],
            "n_process_calls": self.n_process_calls,
        }
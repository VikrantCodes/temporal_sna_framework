"""
Baseline Detectors
==================
Common interface for all detection methods evaluated in the experiment harness.

Detectors:
    VolumeBaseline   — activity/volume only (edges + nodes)
    SNABaseline      — structural only (density, clustering, modularity)
    ZScoreBaseline   — wrapper around app.anomaly.zscore_detector.ZScoreDetector
    EWMABaseline     — wrapper around app.anomaly.ewma_detector.EWMADetector
    FusionBaseline   — weighted average of ZScore and EWMA

Every detector returns BaselineResult per window.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.features.feature_vector import FeatureVector
from app.anomaly.zscore_detector import ZScoreDetector
from app.anomaly.ewma_detector import EWMADetector


logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
@dataclass
class BaselineResult:
    window_id: int
    score: float
    is_anomaly: bool
    detector_name: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "window_id": self.window_id,
            "score": round(self.score, 6),
            "is_anomaly": self.is_anomaly,
            "detector_name": self.detector_name,
            "details": self.details,
        }


# ------------------------------------------------------------------
class BaseBaseline(ABC):
    name: str = "base"

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.min_history_windows = int(
            self.config.get("min_history_windows", 22)
        )
        self._n_windows = 0

    def update(self, fv: FeatureVector) -> BaselineResult:
        self._n_windows += 1
        return self._update(fv)

    @abstractmethod
    def _update(self, fv: FeatureVector) -> BaselineResult:
        raise NotImplementedError

    def _warmup(self) -> bool:
        return self._n_windows <= self.min_history_windows


# ------------------------------------------------------------------
def _max_abs_z(fv: FeatureVector, watched: list[str], ignore: set[str]) -> tuple[float, str]:
    best_z = 0.0
    best_name = ""
    for name in watched:
        key = f"z_{name}"
        val = fv.scalars.get(key)
        if val is None:
            continue
        if name in ignore:
            continue
        if math.isnan(val) or math.isinf(val):
            continue
        if abs(val) > best_z:
            best_z = abs(val)
            best_name = name
    return best_z, best_name


# ------------------------------------------------------------------
class VolumeBaseline(BaseBaseline):
    """Uses only activity volume features (edges, nodes)."""

    name = "volume"

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.watched = ["num_edges", "num_nodes"]
        self.z_threshold = float(self.config.get("z_threshold", 3.0))
        self.score_cap = float(self.config.get("score_cap", 6.0))

    def _update(self, fv: FeatureVector) -> BaselineResult:
        if self._warmup():
            return BaselineResult(
                window_id=fv.window_id, score=0.0, is_anomaly=False,
                detector_name=self.name, details={"phase": "warmup"},
            )
        z, feat = _max_abs_z(fv, self.watched, ignore=set())
        score = min(z / self.score_cap, 1.0)
        return BaselineResult(
            window_id=fv.window_id,
            score=float(score),
            is_anomaly=z >= self.z_threshold,
            detector_name=self.name,
            details={"peak_z": round(z, 4), "peak_feature": feat},
        )


# ------------------------------------------------------------------
class SNABaseline(BaseBaseline):
    """Uses only structural SNA features (no volume, no deltas)."""

    name = "sna"

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.watched = [
            "density", "avg_degree", "avg_clustering",
            "modularity", "num_communities", "giant_component_ratio",
        ]
        self.z_threshold = float(self.config.get("z_threshold", 3.0))
        self.score_cap = float(self.config.get("score_cap", 6.0))

    def _update(self, fv: FeatureVector) -> BaselineResult:
        if self._warmup():
            return BaselineResult(
                window_id=fv.window_id, score=0.0, is_anomaly=False,
                detector_name=self.name, details={"phase": "warmup"},
            )
        z, feat = _max_abs_z(fv, self.watched, ignore=set())
        score = min(z / self.score_cap, 1.0)
        return BaselineResult(
            window_id=fv.window_id,
            score=float(score),
            is_anomaly=z >= self.z_threshold,
            detector_name=self.name,
            details={"peak_z": round(z, 4), "peak_feature": feat},
        )


# ------------------------------------------------------------------
class ZScoreBaseline(BaseBaseline):
    """Wraps the framework's ZScoreDetector."""

    name = "zscore"

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        cfg = dict(self.config)
        cfg.setdefault("min_history_windows", self.min_history_windows)
        self._det = ZScoreDetector(cfg)

    def _update(self, fv: FeatureVector) -> BaselineResult:
        r = self._det.update(fv)
        return BaselineResult(
            window_id=fv.window_id,
            score=float(r.score),
            is_anomaly=bool(r.is_anomaly),
            detector_name=self.name,
            details=r.details,
        )


# ------------------------------------------------------------------
class EWMABaseline(BaseBaseline):
    """Wraps the framework's EWMADetector."""

    name = "ewma"

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        cfg = dict(self.config)
        cfg.setdefault("min_history_windows", self.min_history_windows)
        self._det = EWMADetector(cfg)

    def _update(self, fv: FeatureVector) -> BaselineResult:
        r = self._det.update(fv)
        return BaselineResult(
            window_id=fv.window_id,
            score=float(r.score),
            is_anomaly=bool(r.is_anomaly),
            detector_name=self.name,
            details=r.details,
        )


# ------------------------------------------------------------------
class FusionBaseline(BaseBaseline):
    """Weighted average of ZScore and EWMA (mirrors framework fusion weights)."""

    name = "fusion"

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        cfg = dict(self.config)
        cfg.setdefault("min_history_windows", self.min_history_windows)
        self._z = ZScoreDetector(cfg)
        self._e = EWMADetector(cfg)

        weights = self.config.get("fusion_weights", {})
        self.w_z = float(weights.get("zscore", 0.5))
        self.w_e = float(weights.get("ewma", 0.5))
        self.anomaly_threshold = float(self.config.get("anomaly_threshold", 0.6))

    def _update(self, fv: FeatureVector) -> BaselineResult:
        rz = self._z.update(fv)
        re = self._e.update(fv)

        ready = [r for r in (rz, re) if r.ready]
        if not ready:
            return BaselineResult(
                window_id=fv.window_id, score=0.0, is_anomaly=False,
                detector_name=self.name, details={"phase": "warmup"},
            )

        num = 0.0
        den = 0.0
        if rz.ready:
            num += self.w_z * rz.score
            den += self.w_z
        if re.ready:
            num += self.w_e * re.score
            den += self.w_e
        score = num / den if den > 0 else 0.0

        is_anom = score >= self.anomaly_threshold or rz.is_anomaly or re.is_anomaly

        return BaselineResult(
            window_id=fv.window_id,
            score=float(score),
            is_anomaly=bool(is_anom),
            detector_name=self.name,
            details={
                "zscore_score": round(rz.score, 4),
                "ewma_score": round(re.score, 4),
                "anomaly_threshold": self.anomaly_threshold,
            },
        )


# ------------------------------------------------------------------
def build_default_baselines(base_config: dict) -> list[BaseBaseline]:
    """Instantiate the five default baselines from the base framework config."""
    anomaly_cfg = base_config.get("anomaly", {})
    min_hist = int(anomaly_cfg.get("min_history_windows", 22))

    zscore_cfg = dict(anomaly_cfg.get("detectors", {}).get("zscore", {}))
    zscore_cfg["min_history_windows"] = min_hist

    ewma_cfg = dict(anomaly_cfg.get("detectors", {}).get("ewma", {}))
    ewma_cfg["min_history_windows"] = min_hist

    fusion_weights = anomaly_cfg.get("fusion", {}).get("weights", {})

    return [
        VolumeBaseline({"min_history_windows": min_hist}),
        SNABaseline({"min_history_windows": min_hist}),
        ZScoreBaseline(zscore_cfg),
        EWMABaseline(ewma_cfg),
        FusionBaseline({
            **zscore_cfg,
            "fusion_weights": fusion_weights,
            "anomaly_threshold": 0.60,
        }),
    ]
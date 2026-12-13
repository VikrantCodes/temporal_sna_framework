"""Robust, windowed CUSUM change-point detector for temporal graph features.

The detector fits its reference location/scale on the caller-supplied clean
training partition only. By default it emits a bounded trailing-window CUSUM
statistic suitable for per-window anomaly scoring. ``score_mode='streaming'``
retains the original unbounded cumulative behavior for explicit legacy studies.
"""
from __future__ import annotations

import numpy as np

from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register


class ChangePointCUSUM(ResearchModel):
    name = "ml.change_point_cusum"
    family = "ml"

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.k = float(self.config.get("reference_drift", 0.5))
        self.min_scale = float(self.config.get("min_scale", 1e-6))
        self.window_size = max(2, int(self.config.get("window_size", 20)))
        self.score_mode = str(self.config.get("score_mode", "windowed")).strip().lower()
        if self.score_mode not in {"windowed", "streaming"}:
            raise ValueError("score_mode must be 'windowed' or 'streaming'")
        if self.k < 0:
            raise ValueError("reference_drift must be nonnegative")
        self.location_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def fit(self, X, y=None, **kwargs):
        values = _as_matrix(X)
        if len(values) < 3:
            raise ValueError("CUSUM requires at least three clean training rows")
        self.location_ = np.median(values, axis=0)
        centered = values - self.location_
        mad = np.median(np.abs(centered), axis=0) * 1.4826
        q25, q75 = np.percentile(values, [25, 75], axis=0)
        iqr_scale = (q75 - q25) / 1.349
        std = np.std(values, axis=0)
        scale = np.where(mad > self.min_scale, mad, iqr_scale)
        scale = np.where(scale > self.min_scale, scale, std)
        # Constant/near-constant training columns have no empirically estimable
        # scale. Use a finite unit fallback, then clip standardized residuals;
        # this behavior is disclosed in metadata and must be audited per feature.
        self.scale_ = np.where(scale > self.min_scale, scale, 1.0).astype(float)
        self.n_features_in_ = int(values.shape[1])
        return self

    def score_samples(self, X, **kwargs) -> np.ndarray:
        if self.location_ is None or self.scale_ is None:
            raise RuntimeError("fit must be called before score_samples")
        values = _as_matrix(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"CUSUM expected {self.n_features_in_} features, got {values.shape[1]}"
            )
        z = np.clip((values - self.location_) / self.scale_, -20.0, 20.0)
        if self.score_mode == "streaming":
            return _streaming_cusum(z, self.k)
        return _windowed_cusum(z, self.k, self.window_size)

    def metadata(self):
        return {
            "name": self.name,
            "family": self.family,
            "score_direction": "higher_is_more_anomalous",
            "algorithm": (
                "rolling_windowed_robust_multivariate_cusum"
                if self.score_mode == "windowed"
                else "legacy_streaming_robust_multivariate_cusum"
            ),
            "algorithm_version": 2 if self.score_mode == "windowed" else 1,
            "score_mode": self.score_mode,
            "window_size": self.window_size if self.score_mode == "windowed" else None,
            "reference_drift": self.k,
            "scale": "training_median_mad_iqr_fallback_then_unit_for_constant_columns",
            "fit_partition": "caller_supplied_clean_training_rows",
            "score_semantics": (
                "maximum two-sided CUSUM statistic in the trailing window; bounded temporal support"
                if self.score_mode == "windowed"
                else "two-sided CUSUM accumulated from the first supplied row without automatic reset"
            ),
        }


def _as_matrix(X) -> np.ndarray:
    values = np.asarray(X, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"X must be a 2-D matrix, got shape={values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("X must be finite; clean and impute with train-only parameters first")
    return values


def _streaming_cusum(z: np.ndarray, k: float) -> np.ndarray:
    positive = np.zeros(z.shape[1], dtype=float)
    negative = np.zeros(z.shape[1], dtype=float)
    scores = np.zeros(z.shape[0], dtype=float)
    for i, row in enumerate(z):
        positive = np.maximum(0.0, positive + row - k)
        negative = np.maximum(0.0, negative - row - k)
        scores[i] = float(max(np.max(positive), np.max(negative)))
    return scores


def _windowed_cusum(z: np.ndarray, k: float, window_size: int) -> np.ndarray:
    """Score every row using a fresh CUSUM initialized at its trailing-window edge.

    The score cannot accumulate indefinitely from a distant historical event.
    Within each window, the usual recursive positive and negative CUSUMs reset
    at zero for every feature. Complexity is O(n * window_size * n_features),
    which is small for the project's hundreds of graph windows and feature count.
    """
    scores = np.zeros(z.shape[0], dtype=float)
    for i in range(z.shape[0]):
        start = max(0, i - window_size + 1)
        segment = z[start:i + 1]
        positive = np.zeros(z.shape[1], dtype=float)
        negative = np.zeros(z.shape[1], dtype=float)
        peak = 0.0
        for row in segment:
            positive = np.maximum(0.0, positive + row - k)
            negative = np.maximum(0.0, negative - row - k)
            peak = max(peak, float(np.max(positive)), float(np.max(negative)))
        scores[i] = peak
    return scores


register(ModelSpec(name="ml.change_point_cusum", family="ml", factory=ChangePointCUSUM))

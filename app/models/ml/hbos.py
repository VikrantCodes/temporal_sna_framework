"""Histogram-Based Outlier Score (HBOS) for temporal SNA feature vectors.

The model is fitted only on rows passed to fit() (the orchestrator passes clean
chronological training rows). It estimates smoothed per-feature histograms and
sums marginal negative log probabilities. Values outside the fitted feature
range receive an additional tail penalty. Higher scores mean more anomalous.

HBOS assumes feature independence; it is included as a lightweight comparison
baseline, not as a substitute for a multivariate density model.
"""
from __future__ import annotations

import numpy as np

from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register


class HistogramOutlierScore(ResearchModel):
    name = "ml.histogram_outlier_score"
    family = "ml"

    def __init__(self, config=None):
        cfg = config or {}
        self.n_bins = int(cfg.get("n_bins", 10))
        self.smoothing = float(cfg.get("smoothing", 0.5))
        self.tail_weight = float(cfg.get("tail_weight", 2.0))
        if self.n_bins < 2 or self.n_bins > 100:
            raise ValueError("n_bins must be in the range 2..100")
        if not np.isfinite(self.smoothing) or self.smoothing <= 0:
            raise ValueError("smoothing must be a finite positive value")
        if not np.isfinite(self.tail_weight) or self.tail_weight < 0:
            raise ValueError("tail_weight must be finite and nonnegative")
        self.edges_: list[np.ndarray] | None = None
        self.log_probabilities_: list[np.ndarray] | None = None
        self.lower_: np.ndarray | None = None
        self.upper_: np.ndarray | None = None
        self.span_: np.ndarray | None = None
        self.n_features_in_: int | None = None
        self.n_bins_effective_: int | None = None

    @staticmethod
    def _matrix(X, *, name: str) -> np.ndarray:
        values = np.asarray(X, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError(f"{name} must be a 2-D matrix with at least one feature")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values; impute using training-only parameters first")
        return values

    def fit(self, X, y=None, **kwargs):
        values = self._matrix(X, name="X")
        if values.shape[0] < 4:
            raise ValueError("HBOS requires at least four clean training rows")
        # Avoid dozens of mostly-empty bins on small smoke/development splits.
        n_bins = min(self.n_bins, max(2, int(np.sqrt(values.shape[0]))))
        self.n_bins_effective_ = int(n_bins)
        lower = np.min(values, axis=0)
        upper = np.max(values, axis=0)
        spans = upper - lower
        fallback = np.maximum(np.maximum(np.abs(lower), np.abs(upper)), 1.0) * 1e-6
        spans = np.where(spans > 1e-12, spans, fallback)
        pad = np.maximum(spans * 1e-6, 1e-12)
        edges_list: list[np.ndarray] = []
        log_probabilities: list[np.ndarray] = []
        for j in range(values.shape[1]):
            lo = float(lower[j] - pad[j])
            hi = float(upper[j] + pad[j])
            edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
            counts, _ = np.histogram(values[:, j], bins=edges)
            probs = (counts.astype(np.float64) + self.smoothing) / (
                float(values.shape[0]) + self.smoothing * n_bins
            )
            edges_list.append(edges)
            log_probabilities.append(np.log(np.maximum(probs, np.finfo(np.float64).tiny)))
        self.edges_ = edges_list
        self.log_probabilities_ = log_probabilities
        self.lower_ = lower.astype(np.float64)
        self.upper_ = upper.astype(np.float64)
        self.span_ = spans.astype(np.float64)
        self.n_features_in_ = int(values.shape[1])
        return self

    def score_samples(self, X, **kwargs) -> np.ndarray:
        if self.edges_ is None or self.log_probabilities_ is None or self.span_ is None:
            raise RuntimeError("Model must be fitted before scoring")
        values = self._matrix(X, name="X")
        if values.shape[1] != self.n_features_in_:
            raise ValueError(f"HBOS expected {self.n_features_in_} features, got {values.shape[1]}")
        result = np.zeros(values.shape[0], dtype=np.float64)
        assert self.lower_ is not None and self.upper_ is not None
        for j, (edges, log_probs) in enumerate(zip(self.edges_, self.log_probabilities_)):
            column = values[:, j]
            bin_idx = np.searchsorted(edges, column, side="right") - 1
            bin_idx = np.clip(bin_idx, 0, len(log_probs) - 1)
            result += -log_probs[bin_idx]
            # Histogram bins are trained on the clean reference range. A value
            # far outside that range must not inherit the edge-bin probability
            # with no penalty. Scale the tail by the training range per feature.
            distance = np.maximum(self.lower_[j] - column, column - self.upper_[j])
            distance = np.maximum(distance, 0.0)
            result += self.tail_weight * np.log1p(distance / max(float(self.span_[j]), 1e-12))
        return result.astype(np.float64)

    def metadata(self):
        return {
            **super().metadata(),
            "algorithm": "smoothed_histogram_based_outlier_score",
            "n_bins_requested": self.n_bins,
            "n_bins_effective": self.n_bins_effective_,
            "smoothing": self.smoothing,
            "tail_weight": self.tail_weight,
            "fit_partition": "caller_supplied_clean_training_rows",
            "feature_assumption": "independent_marginal_histograms",
            "score_direction": "higher_is_more_anomalous",
        }


register(ModelSpec(HistogramOutlierScore.name, HistogramOutlierScore.family, HistogramOutlierScore))

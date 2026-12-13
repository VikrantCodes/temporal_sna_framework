"""Training-reference normalization for heterogeneous anomaly scores.

Transforms each detector's raw scores into an empirical percentile relative to
its training-reference distribution. Higher normalized values indicate scores
that are more anomalous relative to that detector's reference distribution.
This value is NOT a probability of anomaly and does NOT prove cross-model
calibration; it is a consistent rank-based scale useful for research fusion.
Fit using the clean training prefix only, never validation/test labels.
"""
from __future__ import annotations

import numpy as np


class TrainingPercentileNormalizer:
    def __init__(self, *, higher_is_more_anomalous: bool = True, min_reference_samples: int = 4):
        self.higher_is_more_anomalous = bool(higher_is_more_anomalous)
        self.min_reference_samples = max(2, int(min_reference_samples))
        self._reference: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._reference is not None

    @property
    def reference_size(self) -> int:
        return int(len(self._reference)) if self._reference is not None else 0

    def fit(self, reference_scores) -> "TrainingPercentileNormalizer":
        scores = np.asarray(reference_scores, dtype=float).reshape(-1)
        scores = scores[np.isfinite(scores)]
        if len(scores) < self.min_reference_samples:
            raise ValueError(
                f"at least {self.min_reference_samples} finite reference scores are required; got {len(scores)}"
            )
        self._reference = np.sort(scores, kind="mergesort")
        return self

    def transform(self, scores) -> np.ndarray:
        if self._reference is None:
            raise RuntimeError("normalizer must be fit on training-reference scores first")
        values = np.asarray(scores, dtype=float)
        out = np.full(values.shape, np.nan, dtype=float)
        finite = np.isfinite(values)
        # Empirical CDF using right insertion: ties map to the upper rank.
        cdf = np.searchsorted(self._reference, values[finite], side="right") / len(self._reference)
        out[finite] = cdf if self.higher_is_more_anomalous else (1.0 - cdf)
        return np.clip(out, 0.0, 1.0)

    def transform_one(self, score: float) -> float | None:
        out = self.transform([score])[0]
        return float(out) if np.isfinite(out) else None

    def metadata(self) -> dict:
        if not self.is_fitted:
            return {"method": "training_reference_percentile", "fitted": False, "reference_size": 0}
        return {
            "method": "training_reference_percentile",
            "fitted": True,
            "reference_size": self.reference_size,
            "higher_is_more_anomalous": self.higher_is_more_anomalous,
            "interpretation": "empirical rank relative to training reference; not a probability",
        }

"""Robust covariance anomaly detector with bounded fitting and explicit score direction.

The estimator is fitted on clean chronological training rows only by the caller. For
large feature tables, a deterministic subsample bounds the O(n^3) covariance fit.
Higher output scores always mean more anomalous.
"""
from __future__ import annotations

import numpy as np
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register


class RobustCovarianceModel(ResearchModel):
    name = "ml.robust_covariance"
    family = "ml"

    def __init__(self, config=None):
        self.config = config or {}
        self.contamination = float(self.config.get("contamination", 0.05))
        self.max_fit_samples = int(self.config.get("max_fit_samples", 2500))
        self.random_state = int(self.config.get("random_state", 42))
        self.support_fraction = self.config.get("support_fraction", None)
        if not 0.0 < self.contamination < 0.5:
            raise ValueError("contamination must be in (0, 0.5)")
        if self.max_fit_samples < 10:
            raise ValueError("max_fit_samples must be at least 10")
        self.model = None
        self.mean_ = None
        self.scale_ = None
        self.fit_rows_ = 0

    @staticmethod
    def _matrix(X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
            raise ValueError("robust covariance requires a non-empty 2-D feature matrix")
        if not np.isfinite(X).all():
            raise ValueError("robust covariance input contains non-finite values (NaN or infinity)")
        return X

    def fit(self, X, y=None, **kwargs):
        from sklearn.covariance import EllipticEnvelope
        X = self._matrix(X)
        rng = np.random.default_rng(self.random_state)
        if len(X) > self.max_fit_samples:
            idx = np.sort(rng.choice(len(X), size=self.max_fit_samples, replace=False))
            fit_X = X[idx]
        else:
            fit_X = X
        self.mean_ = fit_X.mean(axis=0)
        self.scale_ = fit_X.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        standardized = (fit_X - self.mean_) / self.scale_
        if len(standardized) <= standardized.shape[1] + 1:
            raise ValueError(
                f"robust covariance needs more fit rows than features + 1; got {len(standardized)} rows and {standardized.shape[1]} features"
            )
        self.model = EllipticEnvelope(
            contamination=self.contamination,
            random_state=self.random_state,
            support_fraction=self.support_fraction,
        )
        self.model.fit(standardized)
        self.fit_rows_ = int(len(fit_X))
        return self

    def score_samples(self, X, **kwargs):
        if self.model is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("RobustCovarianceModel.fit must be called before score_samples")
        X = self._matrix(X)
        standardized = (X - self.mean_) / self.scale_
        # EllipticEnvelope's decision_function is larger for inliers.
        return -np.asarray(self.model.decision_function(standardized), dtype=float)

    def metadata(self):
        return {
            **super().metadata(),
            "contamination": self.contamination,
            "max_fit_samples": self.max_fit_samples,
            "actual_fit_rows": self.fit_rows_,
            "score_orientation": "negative_decision_function; higher_is_more_anomalous",
            "training_only_scaling": True,
        }


register(ModelSpec(RobustCovarianceModel.name, RobustCovarianceModel.family, RobustCovarianceModel, backends=("cpu",)))

"""Novelty-mode Local Outlier Factor baseline; higher scores mean anomalous."""
from __future__ import annotations
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register


class LocalOutlierFactorModel(ResearchModel):
    name = "ml.local_outlier_factor"
    family = "ml"

    def __init__(self, config=None):
        c = config or {}
        self.n_neighbors = int(c.get("n_neighbors", 20))
        self.contamination = c.get("contamination", "auto")
        self.scaler = StandardScaler()
        self.model = None
        self.fitted = False

    def fit(self, X, y=None, **kwargs):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) < 3:
            raise ValueError("Local Outlier Factor requires at least 3 training rows")
        self.scaler.fit(X)
        k = min(self.n_neighbors, len(X) - 1)
        self.model = LocalOutlierFactor(
            n_neighbors=max(2, k), contamination=self.contamination, novelty=True,
        )
        self.model.fit(self.scaler.transform(X))
        self.fitted = True
        return self

    def score_samples(self, X, **kwargs):
        if not self.fitted:
            raise RuntimeError("Model must be fitted before scoring")
        # sklearn LOF scores more normal samples higher; negate to align the
        # project convention: higher score = more anomalous.
        return -np.asarray(self.model.score_samples(self.scaler.transform(np.asarray(X, dtype=float))))

    def metadata(self):
        return {**super().metadata(), "n_neighbors": self.n_neighbors,
                "contamination": self.contamination, "novelty_mode": True,
                "score_direction": "higher_is_more_anomalous"}


register(ModelSpec(LocalOutlierFactorModel.name, LocalOutlierFactorModel.family, LocalOutlierFactorModel))

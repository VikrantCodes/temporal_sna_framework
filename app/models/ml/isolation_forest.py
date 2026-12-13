from __future__ import annotations
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register


class IsolationForestModel(ResearchModel):
    name = "ml.isolation_forest"
    family = "ml"

    def __init__(self, config=None):
        c = config or {}
        self.n_estimators = int(c.get("n_estimators", 200))
        self.contamination = c.get("contamination", "auto")
        self.random_state = int(c.get("random_state", 42))
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.fitted = False

    def fit(self, X, y=None, **kwargs):
        X = np.asarray(X, dtype=float)
        self.scaler.fit(X)
        self.model.fit(self.scaler.transform(X))
        self.fitted = True
        return self

    def score_samples(self, X, **kwargs):
        if not self.fitted:
            raise RuntimeError("Model must be fitted before scoring")
        raw = self.model.decision_function(self.scaler.transform(np.asarray(X, dtype=float)))
        # sklearn's decision_function is higher for normal points; invert and normalize.
        return 1.0 / (1.0 + np.exp(5.0 * raw))


register(ModelSpec(IsolationForestModel.name, IsolationForestModel.family, IsolationForestModel))

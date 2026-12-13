from __future__ import annotations
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register


class OneClassSVMModel(ResearchModel):
    name = "ml.one_class_svm"
    family = "ml"

    def __init__(self, config=None):
        c = config or {}
        self.nu = float(c.get("nu", 0.05))
        self.kernel = str(c.get("kernel", "rbf"))
        self.gamma = c.get("gamma", "scale")
        self.scaler = StandardScaler()
        self.model = OneClassSVM(nu=self.nu, kernel=self.kernel, gamma=self.gamma)
        self.fitted = False

    def fit(self, X, y=None, **kwargs):
        self.scaler.fit(np.asarray(X, dtype=float))
        self.model.fit(self.scaler.transform(np.asarray(X, dtype=float)))
        self.fitted = True
        return self

    def score_samples(self, X, **kwargs):
        if not self.fitted:
            raise RuntimeError("Model must be fitted before scoring")
        raw = self.model.decision_function(self.scaler.transform(np.asarray(X, dtype=float)))
        return 1.0 / (1.0 + np.exp(5.0 * raw))


register(ModelSpec(OneClassSVMModel.name, OneClassSVMModel.family, OneClassSVMModel))

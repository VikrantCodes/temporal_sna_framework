"""Common model interfaces for portable research experiments."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any


class ResearchModel(ABC):
    name: str
    family: str

    @abstractmethod
    def fit(self, X, y=None, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def score_samples(self, X, **kwargs):
        """Return anomaly score where larger means more anomalous."""
        raise NotImplementedError

    def predict(self, X, threshold: float | None = None, **kwargs):
        scores = self.score_samples(X, **kwargs)
        if threshold is None:
            threshold = float(__import__("numpy").quantile(scores, 0.95)) if len(scores) else 0.5
        return (scores >= threshold).astype(int)

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "score_direction": "higher_is_more_anomalous",
        }

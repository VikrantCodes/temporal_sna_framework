"""
Feature Store
=============
Rolling in-memory store of FeatureVector objects.
Provides a matrix view ready for ML / anomaly detection.

The store is the SINGLE SOURCE OF TRUTH for downstream modules.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from app.features.feature_vector import FeatureVector


class FeatureStore:
    def __init__(self, maxlen: int = 1000):
        self.maxlen = maxlen
        self._vectors: deque[FeatureVector] = deque(maxlen=maxlen)
        self._feature_names: list[str] = []

    # ------------------------------------------------------------------
    def append(self, fv: FeatureVector) -> None:
        self._vectors.append(fv)
        known = set(self._feature_names)
        for k in fv.scalars:
            if k not in known:
                self._feature_names.append(k)
                known.add(k)

    def extend(self, fvs: list[FeatureVector]) -> None:
        for fv in fvs:
            self.append(fv)

    # ------------------------------------------------------------------
    def get_latest(self) -> Optional[FeatureVector]:
        return self._vectors[-1] if self._vectors else None

    def get_history(self) -> list[FeatureVector]:
        return list(self._vectors)

    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    def __len__(self) -> int:
        return len(self._vectors)

    # ------------------------------------------------------------------
    def to_matrix(self) -> tuple[np.ndarray, list[str]]:
        """Return (n_windows x n_features) matrix and feature names."""
        if not self._vectors or not self._feature_names:
            return np.zeros((0, 0), dtype=float), []
        names = self._feature_names
        rows = [
            [float(fv.scalars.get(n, 0.0)) for n in names]
            for fv in self._vectors
        ]
        return np.array(rows, dtype=float), list(names)

    def to_matrix_for(self, prefixes: list[str]) -> tuple[np.ndarray, list[str]]:
        """Return only features whose name starts with any of the given prefixes."""
        names = [
            n for n in self._feature_names
            if any(n.startswith(p) for p in prefixes)
        ]
        if not names or not self._vectors:
            return np.zeros((0, 0), dtype=float), names
        rows = [
            [float(fv.scalars.get(n, 0.0)) for n in names]
            for fv in self._vectors
        ]
        return np.array(rows, dtype=float), names

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "n_vectors": len(self._vectors),
            "n_features": len(self._feature_names),
            "maxlen": self.maxlen,
            "prefixes": sorted({n.split("_", 1)[0] for n in self._feature_names}),
        }
"""
Rolling Statistics
==================
Per-feature rolling mean, std, min, max, and z-score.

CRITICAL: The caller must push() a value AFTER computing stats for that
value, so the baseline never includes the value it is scoring.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RollingStats:
    name: str
    window_size: int = 20
    _history: deque[float] = field(default_factory=lambda: deque())

    def __post_init__(self) -> None:
        # Ensure maxlen is respected even if deque was pre-created
        if self._history.maxlen != self.window_size:
            self._history = deque(self._history, maxlen=self.window_size)

    # ------------------------------------------------------------------
    def push(self, value: float) -> None:
        if value is None:
            return
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        if math.isnan(v) or math.isinf(v):
            return
        self._history.append(v)

    # ------------------------------------------------------------------
    def mean(self) -> Optional[float]:
        if len(self._history) < 2:
            return None
        return statistics.fmean(self._history)

    def std(self) -> Optional[float]:
        if len(self._history) < 2:
            return None
        return statistics.pstdev(self._history)

    def z_score(self, value: float, eps: float = 1e-9) -> Optional[float]:
        mean = self.mean()
        std = self.std()
        if mean is None or std is None:
            return None
        return (float(value) - mean) / (std + eps)

    def min(self) -> Optional[float]:
        return min(self._history) if self._history else None

    def max(self) -> Optional[float]:
        return max(self._history) if self._history else None

    def __len__(self) -> int:
        return len(self._history)
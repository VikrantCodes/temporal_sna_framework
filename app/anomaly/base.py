"""
Detector Interface
==================
Adds snapshot/restore for detached counterfactual evaluation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.features.feature_vector import FeatureVector


@dataclass
class DetectorResult:
    detector_name: str
    score: float
    is_anomaly: bool
    top_features: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    ready: bool = True


class BaseDetector(ABC):
    name: str = "base"

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))

    @abstractmethod
    def update(self, fv: FeatureVector) -> DetectorResult:
        raise NotImplementedError

    # --- state management (for detached CF evaluation) ---
    def snapshot_state(self) -> Any:
        """Return a serialisable snapshot of the detector's internal state."""
        return None

    def restore_state(self, state: Any) -> None:
        """Restore internal state from a snapshot."""
        return

    def reset(self) -> None:
        return
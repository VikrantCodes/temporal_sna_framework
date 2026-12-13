"""Canonical, research-only detector evidence contract.

The contract deliberately separates raw scores, caller-calibrated normalized
scores, and binary decisions. Raw scores from different detectors must never be
averaged directly. ``score_comparable`` must be true only when the producer has
mapped the score to a documented common scale using training/validation data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping


def _finite_optional(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite or None")
    return number


def _copy_mapping(value: Mapping[str, Any] | None) -> dict[str, Any]:
    return dict(value or {})


@dataclass(frozen=True)
class DetectorEvidence:
    """Evidence emitted by one detector for one temporal window.

    ``normalized_score`` is a value on a caller-defined 0..1 scale, not a
    probability. It participates in cross-model aggregation only when
    ``score_comparable=True``. ``decision`` is tri-state so unavailable or
    intentionally unthresholded results are not mistaken for a negative.
    """

    window_id: int
    model_name: str
    family: str
    raw_score: float | None = None
    normalized_score: float | None = None
    decision: bool | None = None
    threshold: float | None = None
    confidence: float | None = None
    calibration_status: str = "uncalibrated"
    score_comparable: bool = False
    supporting_features: Mapping[str, Any] = field(default_factory=dict)
    available: bool = True
    reason: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.window_id) < 0:
            raise ValueError("window_id must be non-negative")
        if not str(self.model_name).strip():
            raise ValueError("model_name must be non-empty")
        if not str(self.family).strip():
            raise ValueError("family must be non-empty")
        for name in ("raw_score", "normalized_score", "threshold", "confidence"):
            val = _finite_optional(getattr(self, name), name)
            object.__setattr__(self, name, val)
        if self.normalized_score is not None and not 0.0 <= self.normalized_score <= 1.0:
            raise ValueError("normalized_score must be in [0, 1]")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if self.score_comparable and self.normalized_score is None:
            raise ValueError("score_comparable=True requires normalized_score")
        if self.decision not in (True, False, None):
            raise ValueError("decision must be True, False, or None")
        object.__setattr__(self, "window_id", int(self.window_id))
        object.__setattr__(self, "model_name", str(self.model_name))
        object.__setattr__(self, "family", str(self.family))
        object.__setattr__(self, "calibration_status", str(self.calibration_status))
        object.__setattr__(self, "supporting_features", _copy_mapping(self.supporting_features))
        object.__setattr__(self, "metadata", _copy_mapping(self.metadata))

    @classmethod
    def unavailable(
        cls, window_id: int, model_name: str, family: str, reason: str,
    ) -> "DetectorEvidence":
        """Represent a disabled/failed detector without fabricating a negative."""
        return cls(
            window_id=window_id,
            model_name=model_name,
            family=family,
            available=False,
            reason=reason,
            calibration_status="missing",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "model_name": self.model_name,
            "family": self.family,
            "raw_score": self.raw_score,
            "normalized_score": self.normalized_score,
            "decision": self.decision,
            "threshold": self.threshold,
            "confidence": self.confidence,
            "calibration_status": self.calibration_status,
            "score_comparable": self.score_comparable,
            "supporting_features": dict(self.supporting_features),
            "available": self.available,
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }

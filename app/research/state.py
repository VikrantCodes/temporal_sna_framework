"""Canonical research-only collective state for one temporal graph window."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from app.research.evidence import DetectorEvidence
from app.research.evidence_fusion import EvidenceFusionResult


def _finite_tree(value: Any) -> Any:
    """Convert common scientific Python values into deterministic JSON-safe data."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "tolist"):
        try:
            return _finite_tree(value.tolist())
        except (ValueError, TypeError):
            pass
    if hasattr(value, "item"):
        try:
            return _finite_tree(value.item())
        except (ValueError, TypeError):
            pass
    if isinstance(value, Mapping):
        return {str(k): _finite_tree(v) for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if isinstance(value, set):
            items = sorted(items, key=str)
        return [_finite_tree(v) for v in items]
    return str(value)


@dataclass(frozen=True)
class CollectiveState:
    """All observable evidence available to the research controller at a window.

    This object must not contain benchmark ground-truth labels or future-window
    information. Risk values remain separate from anomaly detector evidence.
    """

    window_id: int
    timestamp: str | None = None
    temporal_context: Mapping[str, Any] = field(default_factory=dict)
    graph_context: Mapping[str, Any] = field(default_factory=dict)
    sna_context: Mapping[str, Any] = field(default_factory=dict)
    detector_evidence: tuple[DetectorEvidence, ...] = ()
    fused_evidence: EvidenceFusionResult | None = None
    anomaly_characteristics: Mapping[str, Any] = field(default_factory=dict)
    risk_state: Mapping[str, Any] = field(default_factory=dict)
    uncertainty_state: Mapping[str, Any] = field(default_factory=dict)
    history_state: Mapping[str, Any] = field(default_factory=dict)
    mitigation_context: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.window_id) < 0:
            raise ValueError("window_id must be non-negative")
        ids = {e.window_id for e in self.detector_evidence}
        if ids and ids != {int(self.window_id)}:
            raise ValueError(f"all detector evidence must match window_id={self.window_id}; got {ids}")
        object.__setattr__(self, "window_id", int(self.window_id))
        for key in (
            "temporal_context", "graph_context", "sna_context", "anomaly_characteristics",
            "risk_state", "uncertainty_state", "history_state", "mitigation_context", "metadata",
        ):
            object.__setattr__(self, key, _finite_tree(getattr(self, key)))
        object.__setattr__(self, "detector_evidence", tuple(self.detector_evidence))

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "timestamp": self.timestamp,
            "temporal_context": _finite_tree(self.temporal_context),
            "graph_context": _finite_tree(self.graph_context),
            "sna_context": _finite_tree(self.sna_context),
            "detector_evidence": [e.to_dict() for e in self.detector_evidence],
            "fused_evidence": self.fused_evidence.to_dict() if self.fused_evidence else None,
            "anomaly_characteristics": _finite_tree(self.anomaly_characteristics),
            "risk_state": _finite_tree(self.risk_state),
            "uncertainty_state": _finite_tree(self.uncertainty_state),
            "history_state": _finite_tree(self.history_state),
            "mitigation_context": _finite_tree(self.mitigation_context),
            "metadata": _finite_tree(self.metadata),
        }

    def with_fusion(self, fusion: EvidenceFusionResult) -> "CollectiveState":
        if fusion.window_id != self.window_id:
            raise ValueError("fusion result belongs to another window")
        return CollectiveState(
            window_id=self.window_id,
            timestamp=self.timestamp,
            temporal_context=self.temporal_context,
            graph_context=self.graph_context,
            sna_context=self.sna_context,
            detector_evidence=self.detector_evidence,
            fused_evidence=fusion,
            anomaly_characteristics=self.anomaly_characteristics,
            risk_state=self.risk_state,
            uncertainty_state=self.uncertainty_state,
            history_state=self.history_state,
            mitigation_context=self.mitigation_context,
            metadata=self.metadata,
        )

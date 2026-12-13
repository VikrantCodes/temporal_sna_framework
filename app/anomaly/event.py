"""
AnomalyEvent
============
The structured output of every detector.

A score alone is useless — downstream modules (risk, mitigation, dashboard)
need to know WHICH metrics contributed and WHICH nodes/communities changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any


VALID_LEVELS = {"node", "edge", "community", "network", "contextual", "mixed"}
VALID_RISKS = {"low", "medium", "high", "critical"}


@dataclass
class AnomalyEvent:
    anomaly_id: str
    window_id: int
    start_time: datetime
    end_time: datetime

    # which detector(s) produced this
    sources: list[str] = field(default_factory=list)

    # normalized score in [0, 1]
    score: float = 0.0

    # classification
    level: str = "network"     # node | edge | community | network | contextual | mixed
    risk: str = "low"          # low | medium | high | critical

    # evidence
    top_features: list[dict[str, Any]] = field(default_factory=list)
    affected_nodes: list[str] = field(default_factory=list)
    affected_communities: list[int] = field(default_factory=list)

    # free-form per-detector details
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "anomaly_id": self.anomaly_id,
            "window_id": self.window_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "sources": list(self.sources),
            "score": round(self.score, 6),
            "level": self.level,
            "risk": self.risk,
            "top_features": self.top_features,
            "affected_nodes": self.affected_nodes,
            "affected_communities": self.affected_communities,
            "details": self.details,
        }

    def __repr__(self) -> str:
        return (
            f"AnomalyEvent(w={self.window_id}, score={self.score:.3f}, "
            f"level={self.level}, risk={self.risk}, sources={self.sources})"
        )
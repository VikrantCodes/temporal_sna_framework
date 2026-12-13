"""
Action Schema
=============
Structured output from the AI monitoring agent.

The LLM is only allowed to select from a fixed catalog of actions
(see action_catalog.py). It cannot invent arbitrary graph operations.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


VALID_ACTION_TYPES = {
    "NO_ACTION",
    "EDGE_PRUNING",
    "EDGE_DOWNWEIGHTING",
    "NODE_ACTIVITY_THROTTLING",
    "SUBGRAPH_ISOLATION_SIMULATION",
}


@dataclass
class ActionDecision:
    window_id: int
    action: str                              # one of VALID_ACTION_TYPES
    targets: list[str] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    confidence: float = 0.0                  # [0, 1]
    source: str = "unknown"                  # "lm_studio" | "fallback"

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "action": self.action,
            "targets": list(self.targets),
            "parameters": dict(self.parameters),
            "reason": self.reason,
            "confidence": round(float(self.confidence), 4),
            "source": self.source,
        }

    def __repr__(self) -> str:
        return (
            f"ActionDecision(w={self.window_id}, action={self.action}, "
            f"targets={len(self.targets)}, conf={self.confidence:.2f}, "
            f"src={self.source})"
        )
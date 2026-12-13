"""
MitigationResult — allows None when CF is skipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class MitigationResult:
    window_id: int
    action: str
    accepted: bool

    baseline_score: float
    counterfactual_score: Optional[float] = None

    reduction: Optional[float] = None
    reduction_ratio: Optional[float] = None
    reduction_pct: Optional[float] = None
    intervention_cost: float = 0.0
    mitigation_score: Optional[float] = None

    baseline_metrics: dict[str, Any] = field(default_factory=dict)
    counterfactual_metrics: dict[str, Any] = field(default_factory=dict)
    modifications: dict[str, Any] = field(default_factory=dict)

    tried_actions: list[dict[str, Any]] = field(default_factory=list)
    source: str = "unknown"
    reason: str = ""
    cf_evaluated: bool = False

    def to_dict(self) -> dict[str, Any]:
        def r(x):
            return None if x is None else round(x, 6)
        return {
            "window_id": self.window_id,
            "action": self.action,
            "accepted": self.accepted,
            "baseline_score": round(self.baseline_score, 6),
            "counterfactual_score": r(self.counterfactual_score),
            "reduction": r(self.reduction),
            "reduction_ratio": r(self.reduction_ratio),
            "reduction_pct": None if self.reduction_pct is None else round(self.reduction_pct, 2),
            "intervention_cost": round(self.intervention_cost, 4),
            "mitigation_score": r(self.mitigation_score),
            "baseline_metrics": self.baseline_metrics,
            "counterfactual_metrics": self.counterfactual_metrics,
            "modifications": self.modifications,
            "tried_actions": self.tried_actions,
            "source": self.source,
            "reason": self.reason,
            "cf_evaluated": self.cf_evaluated,
        }

    def __repr__(self) -> str:
        if self.cf_evaluated:
            return (
                f"MitigationResult(w={self.window_id}, action={self.action}, "
                f"acc={self.accepted}, Δ={self.reduction:+.4f} "
                f"({self.reduction_pct:+.1f}%), cost={self.intervention_cost:.3f})"
            )
        return (
            f"MitigationResult(w={self.window_id}, action={self.action}, "
            f"acc={self.accepted}, CF=skipped)"
        )
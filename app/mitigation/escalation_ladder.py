"""Human-approved graduated mitigation recommendations; this module never executes actions."""
from __future__ import annotations
from typing import Any


def recommend_escalation(risk_score: float | None, *, persistent_windows: int = 1, min_persistence: int = 2, thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    cfg = {"observe": 0.0, "review": 0.35, "limited": 0.60, "urgent_review": 0.80}
    if thresholds:
        cfg.update({str(k): float(v) for k, v in thresholds.items()})
    try:
        score = float(risk_score)
        finite = score == score and abs(score) != float("inf")
    except (TypeError, ValueError, OverflowError):
        score, finite = None, False
    if not finite or score < 0 or score > 1:
        tier = "insufficient_evidence"
    elif score >= cfg["urgent_review"] and int(persistent_windows) >= int(min_persistence):
        tier = "urgent_review"
    elif score >= cfg["limited"]:
        tier = "limited_review"
    elif score >= cfg["review"]:
        tier = "human_review"
    else:
        tier = "observe"
    return {"tier": tier, "risk_score": score, "persistent_windows": int(persistent_windows), "min_persistence": int(min_persistence), "recommended_action": {"insufficient_evidence":"collect_more_evidence", "observe":"continue_monitoring", "human_review":"request_human_review", "limited_review":"request_limited_mitigation_review", "urgent_review":"urgent_human_review"}[tier], "human_approval_required": True, "executed": False, "external_enforcement": False, "evidence_status": "advisory_only_no_observed_intervention_outcome"}

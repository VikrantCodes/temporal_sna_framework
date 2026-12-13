"""Research-only policy gate for collective-state evidence.

The policy chooses among NO_ACTION, DEFER, and MITIGATE. DEFER is an
explicit terminal abstention: this module does not retrieve additional
 evidence. MITIGATE means only that the evidence/policy gate passed; it does
not mean an action has been selected, counterfactually verified, or executed.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Mapping

from app.research.state import CollectiveState


NO_ACTION = "NO_ACTION"
DEFER = "DEFER"
# Compatibility import alias for earlier research patches. Its serialized
# value is DEFER so new outputs no longer claim that evidence was acquired.
MORE_EVIDENCE = DEFER
MITIGATE = "MITIGATE"
MITIGATE_PROPOSED = "MITIGATE_PROPOSED"
VALID_CONTROLLER_DECISIONS = {NO_ACTION, DEFER, MITIGATE}
VALID_FINAL_DECISIONS = {NO_ACTION, DEFER, MITIGATE_PROPOSED}
VALID_RISK_GATE_MODES = {"level_and_score", "score_only", "level_only"}
VALID_RISK_GATE_ORDERS = {"score_first", "risk_first"}


@dataclass(frozen=True)
class PolicyDecision:
    window_id: int
    decision: str
    reason: str
    score: float | None
    decision_agreement: float | None
    risk_score: float | None
    risk_level: str | None
    evidence_count: int
    policy_version: str = "collective_policy_v2_defer_semantics"

    def __post_init__(self) -> None:
        if self.decision not in VALID_CONTROLLER_DECISIONS:
            raise ValueError(f"invalid controller decision: {self.decision}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DecisionPolicy:
    """Turn observable collective evidence into NO_ACTION/DEFER/MITIGATE.

    ``DEFER`` means the controller declines to act under the current evidence.
    No evidence acquisition or second-stage retrieval is performed here.
    Default risk mode/order preserve the v1 gate's effective order and risk
    semantics. Other modes/orders exist only to support explicit sensitivity
    experiments; they do not modify the frozen traditional risk assessor.
    """

    def __init__(self, config: Mapping[str, Any] | None = None):
        cfg = dict(config or {})
        self.min_available_detectors = int(cfg.get("min_available_detectors", 2))
        self.min_comparable_scores = int(cfg.get("min_comparable_scores", 2))
        self.action_score_threshold = float(cfg.get("action_score_threshold", 0.70))
        self.no_action_score_threshold = float(cfg.get("no_action_score_threshold", 0.30))
        self.min_decision_agreement = float(cfg.get("min_decision_agreement", 0.67))
        self.min_risk_score = float(cfg.get("min_risk_score", 0.35))
        self.actionable_risk_levels = {
            str(x).lower() for x in cfg.get("actionable_risk_levels", ["medium", "high", "critical"])
        }
        self.risk_gate_mode = str(cfg.get("risk_gate_mode", "level_and_score")).lower()
        self.risk_gate_order = str(cfg.get("risk_gate_order", "score_first")).lower()
        if self.min_available_detectors < 1 or self.min_comparable_scores < 1:
            raise ValueError("minimum detector counts must be >= 1")
        if not 0 <= self.no_action_score_threshold < self.action_score_threshold <= 1:
            raise ValueError("require 0 <= no_action_score_threshold < action_score_threshold <= 1")
        if not 0 <= self.min_decision_agreement <= 1:
            raise ValueError("min_decision_agreement must be in [0, 1]")
        if not 0 <= self.min_risk_score <= 1:
            raise ValueError("min_risk_score must be in [0, 1]")
        if self.risk_gate_mode not in VALID_RISK_GATE_MODES:
            raise ValueError(f"risk_gate_mode must be one of {sorted(VALID_RISK_GATE_MODES)}")
        if self.risk_gate_order not in VALID_RISK_GATE_ORDERS:
            raise ValueError(f"risk_gate_order must be one of {sorted(VALID_RISK_GATE_ORDERS)}")

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        return out if out == out and abs(out) != float("inf") else None

    def _risk_is_actionable(self, risk_score: float | None, risk_level: str | None) -> bool:
        level_is_actionable = risk_level in self.actionable_risk_levels if risk_level is not None else None
        score_is_actionable = risk_score is not None and risk_score >= self.min_risk_score
        if self.risk_gate_mode == "score_only":
            return bool(score_is_actionable)
        if self.risk_gate_mode == "level_only":
            return bool(level_is_actionable)
        # Match the old gate: when a level exists, it must be actionable and a
        # present numeric score must meet the score floor. When no level exists,
        # the numeric score alone is the fallback.
        if level_is_actionable is None:
            return bool(score_is_actionable)
        return bool(level_is_actionable and (risk_score is None or score_is_actionable))

    def decide(self, state: CollectiveState) -> PolicyDecision:
        fused = state.fused_evidence
        score = fused.comparable_score_mean if fused else None
        agreement = fused.decision_agreement if fused else None
        count = fused.available_detector_count if fused else sum(e.available for e in state.detector_evidence)
        risk_score = self._optional_float(state.risk_state.get("risk_score"))
        risk_level = state.risk_state.get("risk_level")
        risk_level = str(risk_level).lower() if risk_level is not None else None

        def result(decision: str, reason: str) -> PolicyDecision:
            return PolicyDecision(
                window_id=state.window_id,
                decision=decision,
                reason=reason,
                score=score,
                decision_agreement=agreement,
                risk_score=risk_score,
                risk_level=risk_level,
                evidence_count=int(count),
            )

        if count < self.min_available_detectors:
            return result(DEFER, "insufficient_available_detectors")
        if fused is None or fused.score_detector_count < self.min_comparable_scores or score is None:
            return result(DEFER, "insufficient_comparable_calibrated_scores")

        # In the risk-first variant, a low-risk state is explicitly classified
        # as NO_ACTION before the score's uncertain region can cause DEFER.
        if self.risk_gate_order == "risk_first" and not self._risk_is_actionable(risk_score, risk_level):
            return result(NO_ACTION, "risk_below_research_policy_gate")

        if score <= self.no_action_score_threshold:
            return result(NO_ACTION, "comparable_evidence_below_action_region")
        if score < self.action_score_threshold:
            return result(DEFER, "evidence_in_uncertain_region")
        if agreement is None:
            return result(DEFER, "no_thresholded_detector_decisions_for_agreement")
        if agreement < self.min_decision_agreement:
            return result(DEFER, "detector_decisions_disagree")

        if self.risk_gate_order == "score_first" and not self._risk_is_actionable(risk_score, risk_level):
            return result(NO_ACTION, "risk_below_research_policy_gate")
        return result(MITIGATE, "strong_comparable_evidence_agreement_and_actionable_risk")

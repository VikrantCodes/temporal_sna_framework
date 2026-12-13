"""Composable, local policy roles around the existing composite MonitoringAgent.

These roles are deterministic and advisory; they do not call an LLM or execute
external platform actions. LLM investigator evidence is a separate optional stage.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any

@dataclass
class Investigation:
    window_id: int
    evidence_summary: dict[str, Any]
    target_candidates: list[str]
    confidence: float
    limitations: list[str]

class InvestigatorAgent:
    def investigate(self, window_id: int, feature_row: dict, candidates=()) -> Investigation:
        numeric={k:float(v) for k,v in feature_row.items() if isinstance(v,(int,float)) and v==v}
        top=sorted(numeric.items(),key=lambda kv:abs(kv[1]),reverse=True)[:8]
        targets=sorted({str(n) for n in candidates})
        confidence=min(0.95,0.25+0.08*len(top)+0.05*min(len(targets),5))
        return Investigation(int(window_id),{"largest_absolute_features":top,"feature_count":len(numeric)},targets,confidence,["structural evidence only; does not infer intent/content","candidate targets must be independently validated"])

class PolicyAgent:
    def decide(self, risk_level: str, confidence: float, *, human_approval_required=True) -> dict:
        from app.mitigation.advanced_actions import graduated_response
        return graduated_response(risk_level,confidence,human_approval_required=human_approval_required)

class AuditorAgent:
    def compare(self, before: dict, after: dict, *, harm_key="harm_score", false_positive_cost=1.0) -> dict:
        b=float(before.get(harm_key,0.0)); a=float(after.get(harm_key,0.0))
        fp=max(0.0,float(after.get("false_positives",0))-float(before.get("false_positives",0)))
        reward=(b-a)-float(false_positive_cost)*fp
        return {"baseline_harm":b,"post_action_harm":a,"harm_reduction":b-a,"incremental_false_positives":fp,"reward_proxy":reward,"causal_claim_allowed":False,"observed_outcome_required":True}

    def audit_counterfactual(self, result: dict | None) -> dict:
        """Report score deltas as simulated diagnostics, never as observed harm reduction."""
        if not isinstance(result, dict):
            return {"status":"blocked_no_counterfactual_result","observed_harm_reduction":None,"causal_claim_allowed":False,"observed_outcome_required":True}
        try:
            evaluated=bool(result.get("cf_evaluated", result.get("counterfactual_evaluated", False)))
            before=float(result.get("baseline_score"))
            after=float(result.get("counterfactual_score"))
            if not evaluated or not (before == before and after == after and abs(before) != float("inf") and abs(after) != float("inf")):
                raise ValueError("counterfactual evaluation or finite scores missing")
        except (TypeError, ValueError, OverflowError):
            return {"status":"blocked_counterfactual_incomplete","simulated_anomaly_score_reduction":None,"observed_harm_reduction":None,"causal_claim_allowed":False,"observed_outcome_required":True}
        return {
            "status":"simulation_score_proxy_only",
            "baseline_anomaly_score":before,
            "counterfactual_anomaly_score":after,
            "simulated_anomaly_score_reduction":before-after,
            "observed_harm_reduction":None,
            "causal_claim_allowed":False,
            "observed_outcome_required":True,
            "warning":"An anomaly-score change is not an observed outcome or evidence of real-world mitigation effectiveness.",
        }

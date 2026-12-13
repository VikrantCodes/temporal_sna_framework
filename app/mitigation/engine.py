"""
Mitigation Engine
=================
CF gate uses RiskAssessment.risk_level (the 4-factor risk), NOT AnomalyEvent.risk.
"""

from __future__ import annotations

import logging
from typing import Iterable

from app.agent.action_schema import ActionDecision
from app.anomaly.event import AnomalyEvent
from app.graph.graph_state import GraphSnapshot
from app.mitigation.actions import apply_action
from app.mitigation.evaluator import MitigationEvaluator
from app.mitigation.result import MitigationResult
from app.risk.risk_assessor import RiskAssessment

logger = logging.getLogger(__name__)


class MitigationEngine:
    def __init__(
        self,
        evaluator: MitigationEvaluator,
        config: dict | None = None,
    ):
        config = config or {}
        self.evaluator = evaluator
        self.max_attempts = int(config.get("max_attempts", 3))
        self.cf_enabled_for_risks = set(
            config.get("cf_enabled_for_risks", ["medium", "high", "critical"])
        )

    @staticmethod
    def _is_warmup(event: AnomalyEvent) -> bool:
        return (event.details or {}).get("phase") == "warmup"

    # ------------------------------------------------------------------
    def _skip_result(
        self, event, decision, baseline_metrics, reason
    ) -> MitigationResult:
        return MitigationResult(
            window_id=event.window_id,
            action=decision.action,
            accepted=True,
            baseline_score=float(event.score),
            counterfactual_score=None,
            reduction=None,
            reduction_ratio=None,
            reduction_pct=None,
            intervention_cost=0.0,
            mitigation_score=None,
            baseline_metrics=baseline_metrics,
            counterfactual_metrics={},
            modifications={"type": "SKIP_CF", "edges_modified": 0, "edges_removed": 0},
            tried_actions=[],
            source=decision.source,
            reason=reason,
            cf_evaluated=False,
        )

    # ------------------------------------------------------------------
    def _single_attempt(
        self, decision, snapshot, baseline_score, baseline_state
    ) -> dict:
        modified_graph, modifications = apply_action(snapshot.graph, decision)
        total_edges = snapshot.graph.number_of_edges()

        evaluation = self.evaluator.evaluate_graph(
            modified_graph, snapshot, baseline_state
        )

        (reduction, ratio, pct, cost, mit_score) = self.evaluator.compute_mitigation_score(
            baseline_score=baseline_score,
            counterfactual_score=evaluation["score"],
            edges_modified=modifications.get("edges_modified", 0),
            total_edges=total_edges,
        )

        accepted = self.evaluator.should_accept(mit_score)

        return {
            "action": decision.action,
            "source": decision.source,
            "accepted": accepted,
            "baseline_score": baseline_score,
            "counterfactual_score": evaluation["score"],
            "reduction": reduction,
            "reduction_ratio": ratio,
            "reduction_pct": pct,
            "intervention_cost": cost,
            "mitigation_score": mit_score,
            "modifications": modifications,
            "counterfactual_metrics": self.evaluator.summarise_metrics(evaluation["sna"]),
            "counterfactual_top_features": evaluation["top_features"],
            "counterfactual_is_anomaly": evaluation["is_anomaly"],
        }

    # ------------------------------------------------------------------
    def evaluate(
        self,
        primary_decision: ActionDecision,
        snapshot: GraphSnapshot,
        baseline_event: AnomalyEvent,
        baseline_sna_metrics: dict,
        baseline_state: dict,
        risk: RiskAssessment,                      # NEW parameter
        fallback_decisions: Iterable[ActionDecision] | None = None,
    ) -> MitigationResult:

        # --- Warm-up: skip CF ---
        if self._is_warmup(baseline_event):
            return self._skip_result(
                baseline_event, primary_decision, baseline_sna_metrics,
                "warmup: CF skipped",
            )

        # --- NO_ACTION: skip CF ---
        if primary_decision.action == "NO_ACTION":
            return self._skip_result(
                baseline_event, primary_decision, baseline_sna_metrics,
                "NO_ACTION: CF skipped",
            )

        # --- Risk gate uses 4-factor RiskAssessment.risk_level ---
        if risk.risk_level not in self.cf_enabled_for_risks:
            return self._skip_result(
                baseline_event, primary_decision, baseline_sna_metrics,
                f"risk={risk.risk_level}: CF skipped",
            )

        # --- Run CF ---
        baseline_score = float(baseline_event.score)
        tried: list[dict] = []

        attempt = self._single_attempt(
            primary_decision, snapshot, baseline_score, baseline_state
        )
        tried.append({k: attempt[k] for k in (
            "action", "source", "accepted", "counterfactual_score",
            "reduction", "reduction_ratio", "reduction_pct",
            "intervention_cost", "mitigation_score",
        )})
        if attempt["accepted"]:
            return self._build_result(
                snapshot.window_id, attempt, baseline_sna_metrics, tried
            )

        if fallback_decisions:
            for fb in list(fallback_decisions)[: self.max_attempts - 1]:
                if fb.action in (primary_decision.action, "NO_ACTION"):
                    continue
                attempt2 = self._single_attempt(
                    fb, snapshot, baseline_score, baseline_state
                )
                tried.append({k: attempt2[k] for k in (
                    "action", "source", "accepted", "counterfactual_score",
                    "reduction", "reduction_ratio", "reduction_pct",
                    "intervention_cost", "mitigation_score",
                )})
                if attempt2["accepted"]:
                    return self._build_result(
                        snapshot.window_id, attempt2, baseline_sna_metrics, tried
                    )

        return self._build_result(
            snapshot.window_id, attempt, baseline_sna_metrics, tried
        )

    def _build_result(self, window_id, primary, baseline_metrics, tried) -> MitigationResult:
        return MitigationResult(
            window_id=window_id,
            action=primary["action"],
            accepted=bool(primary["accepted"]),
            baseline_score=float(primary["baseline_score"]),
            counterfactual_score=float(primary["counterfactual_score"]),
            reduction=float(primary["reduction"]),
            reduction_ratio=float(primary["reduction_ratio"]),
            reduction_pct=float(primary["reduction_pct"]),
            intervention_cost=float(primary["intervention_cost"]),
            mitigation_score=float(primary["mitigation_score"]),
            baseline_metrics=baseline_metrics,
            counterfactual_metrics=primary["counterfactual_metrics"],
            modifications=primary["modifications"],
            tried_actions=tried,
            source=primary["source"],
            reason=(
                f"action={primary['action']} "
                f"Δ={primary['reduction']:+.4f} "
                f"({primary['reduction_pct']:+.1f}%) "
                f"cost={primary['intervention_cost']:.3f}"
            ),
            cf_evaluated=True,
        )
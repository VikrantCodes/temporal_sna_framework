"""Offline counterfactual mitigation research stage.

This module evaluates a fixed, auditable catalog of mitigation policies on
COPIES of graph snapshots. It never writes to the production graph/database.
It is intentionally policy-evaluation first; no learned policy is claimed
without independent intervention-outcome labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from app.agent.action_schema import ActionDecision
from app.mitigation import MitigationEngine, MitigationEvaluator
from app.risk.risk_assessor import RiskAssessment


@dataclass(frozen=True)
class PolicySpec:
    name: str
    action: str
    parameter_grid: tuple[dict[str, Any], ...]


DEFAULT_POLICIES = (
    PolicySpec("no_action", "NO_ACTION", ({},)),
    PolicySpec("downweight_0_50", "EDGE_DOWNWEIGHTING", ({"factor": 0.5},)),
    PolicySpec("downweight_0_25", "EDGE_DOWNWEIGHTING", ({"factor": 0.25},)),
    PolicySpec("prune_10", "EDGE_PRUNING", ({"max_edges": 10},)),
    PolicySpec("prune_50", "EDGE_PRUNING", ({"max_edges": 50},)),
    PolicySpec("throttle_5", "NODE_ACTIVITY_THROTTLING", ({"max_out_edges": 5},)),
    PolicySpec("throttle_10", "NODE_ACTIVITY_THROTTLING", ({"max_out_edges": 10},)),
    PolicySpec("isolate", "SUBGRAPH_ISOLATION_SIMULATION", ({"community_id": -1},)),
)


class OfflineMitigationEvaluator:
    """Evaluate candidate policies without changing live state."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.config = config or {}
        self.max_samples = int(self.config.get("max_samples", 48))
        self.accept_threshold = float(self.config.get("accept_threshold", 0.05))
        self.risk_levels = set(self.config.get("risk_levels", ["medium", "high", "critical"]))
        self.policies = self._load_policies(self.config.get("policies"))

    @staticmethod
    def _load_policies(raw: Any) -> tuple[PolicySpec, ...]:
        if not raw:
            return DEFAULT_POLICIES
        specs: list[PolicySpec] = []
        for item in raw:
            specs.append(
                PolicySpec(
                    str(item["name"]),
                    str(item["action"]),
                    tuple(dict(x) for x in item.get("parameters", [{}])),
                )
            )
        return tuple(specs)

    @staticmethod
    def _targets(feature_vector, limit: int = 10) -> list[str]:
        deltas = feature_vector.node_deltas or {}
        rows = deltas.get("top_degree_increase", []) or []
        return [str(x["node"]) for x in rows[:limit] if "node" in x]

    @staticmethod
    def _decision(window_id: int, spec: PolicySpec, targets: list[str], params: dict[str, Any]) -> ActionDecision:
        return ActionDecision(
            window_id=int(window_id),
            action=spec.action,
            targets=list(targets),
            parameters=dict(params),
            reason=f"offline_policy={spec.name}",
            confidence=1.0,
            source="offline_policy",
        )

    def run(
        self,
        *,
        feature_vectors: list,
        snapshots: list,
        events: list,
        risks: list[RiskAssessment],
        labels: np.ndarray | None,
        test_idx: Iterable[int],
        sna_engine,
        extractor,
        anomaly_config: dict[str, Any],
        mitigation_config: dict[str, Any],
        artifact_manager,
    ) -> dict[str, Any]:
        idxs = [int(i) for i in test_idx if 0 <= int(i) < len(feature_vectors)]
        idxs = [i for i in idxs if risks[i].risk_level in self.risk_levels]
        idxs = idxs[: self.max_samples]

        from app.anomaly.engine import AnomalyEngine
        evaluator = MitigationEvaluator(
            sna_engine,
            extractor,
            AnomalyEngine(anomaly_config),
            mitigation_config,
        )
        engine = MitigationEngine(evaluator, mitigation_config)

        # Reconstruct detector state exactly as-of each window. Counterfactual
        # evaluation must begin from the same state convention as the baseline.
        baseline_engine = AnomalyEngine(anomaly_config)
        baseline_states: dict[int, dict] = {}
        for fv in feature_vectors:
            baseline_states[int(fv.window_id)] = baseline_engine.snapshot()
            baseline_engine.process(fv)

        rows: list[dict[str, Any]] = []
        for i in idxs:
            fv = feature_vectors[i]
            event = events[i]
            risk = risks[i]
            snap = snapshots[i]
            targets = self._targets(fv)
            for spec in self.policies:
                for params in spec.parameter_grid:
                    decision = self._decision(fv.window_id, spec, targets, params)
                    result = engine.evaluate(
                        primary_decision=decision,
                        snapshot=snap,
                        baseline_event=event,
                        baseline_sna_metrics={
                            "num_nodes": fv.meta.get("num_nodes"),
                            "num_edges": fv.meta.get("num_edges"),
                        },
                        baseline_state=baseline_states[int(fv.window_id)],
                        risk=risk,
                        fallback_decisions=[],
                    )
                    rec = result.to_dict()
                    rec.update({
                        "policy": spec.name,
                        "label": None if labels is None else int(labels[i]),
                        "risk_level": risk.risk_level,
                    })
                    from app.research.integrated_quality import strict_counterfactual_status
                    strict_status = strict_counterfactual_status(
                        rec, minimum_score=self.accept_threshold
                    )
                    rec.update({
                        "cf_raw_accepted": strict_status["raw_accepted"],
                        "cf_evaluated": strict_status["counterfactual_evaluated"],
                        "cf_strict_verified_accept": strict_status["strict_verified_accept"],
                        "cf_strict_status_reasons": ";".join(strict_status["strict_status_reasons"]),
                    })
                    rows.append(rec)

        df = pd.DataFrame(rows)
        if not df.empty:
            artifact_manager.write_dataframe("mitigation_policy_evaluation.csv", df, "mitigation")

            # Policy selection is descriptive, based only on counterfactual score reduction
            # and intervention cost. It does not use the ground-truth label to pick a policy.
            grouped = (
                df.groupby("policy", dropna=False)
                .agg(
                    n=("window_id", "count"),
                    accepted_rate=("accepted", "mean"),
                    raw_accepted_n=("cf_raw_accepted", "sum"),
                    cf_evaluated_n=("cf_evaluated", "sum"),
                    strict_verified_accept_n=("cf_strict_verified_accept", "sum"),
                    strict_verified_accept_rate=("cf_strict_verified_accept", "mean"),
                    mean_mitigation_score=("mitigation_score", "mean"),
                    mean_reduction_ratio=("reduction_ratio", "mean"),
                    mean_intervention_cost=("intervention_cost", "mean"),
                )
                .reset_index()
                .sort_values(["mean_mitigation_score", "mean_intervention_cost"], ascending=[False, True])
            )
            artifact_manager.write_dataframe("mitigation_policy_summary.csv", grouped, "mitigation")
        else:
            grouped = pd.DataFrame()

        return {
            "enabled": True,
            "status": "complete",
            "sample_windows": len(idxs),
            "policy_count": len(self.policies),
            "label_used_for_policy_selection": False,
            "output_rows": int(len(df)),
            "summary_available": not grouped.empty,
            "live_graph_mutation": False,
            "database_write": False,
        }

"""Research-only comparison of deterministic and LM-selected mitigation.

This module never changes the frozen mitigation implementation. It evaluates:
1. the original deterministic fallback policy used by the baseline agent path;
2. a fixed catalog of research policies; and
3. the LM-selected actions recorded by the agentic evaluator.

All candidate interventions are evaluated through the existing MitigationEngine
on graph copies, using the same sampled windows, baseline detector state, risk
gate, cost model, and acceptance threshold.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from app.agent.action_schema import ActionDecision
from app.agent.fallback_policy import decide_fallback
from app.mitigation import MitigationEvaluator, MitigationEngine
from app.research.agentic import LocalAgenticEvaluator


DEFAULT_CONTROLS = (
    {"name": "fixed_no_action", "action": "NO_ACTION", "parameters": {}},
    {
        "name": "fixed_edge_downweight_0_5",
        "action": "EDGE_DOWNWEIGHTING",
        "parameters": {"factor": 0.5},
    },
    {
        "name": "fixed_edge_prune_50",
        "action": "EDGE_PRUNING",
        "parameters": {"max_edges": 50},
    },
    {
        "name": "fixed_throttle_5",
        "action": "NODE_ACTIVITY_THROTTLING",
        "parameters": {"max_out_edges": 5},
    },
    {
        "name": "fixed_isolation",
        "action": "SUBGRAPH_ISOLATION_SIMULATION",
        "parameters": {"community_id": -1},
    },
)


class MitigationComparisonExperiment:
    DEFAULT_CONTROLS = DEFAULT_CONTROLS

    """Compare deterministic controls with LM-selected mitigation."""

    def __init__(self, config: dict[str, Any], artifact_manager):
        self.config = config or {}
        self.artifacts = artifact_manager
        self.sample_size = int(self.config.get("sample_size", 24))
        self.require_agentic = bool(self.config.get("require_agentic", True))
        raw_controls = self.config.get("fixed_controls") or DEFAULT_CONTROLS
        self.fixed_controls = tuple(self._normalise_control(x) for x in raw_controls)

    @staticmethod
    def _normalise_control(raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": str(raw["name"]),
            "action": str(raw["action"]),
            "parameters": dict(raw.get("parameters") or {}),
        }

    @staticmethod
    def _annotations_from_artifacts(artifact_manager) -> dict[int, dict[str, Any]]:
        run_dir = getattr(artifact_manager, "run_dir", None)
        if run_dir is None:
            return {}
        path = Path(run_dir) / "benchmark" / "window_annotations.json"
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(payload, list):
            return {}
        out: dict[int, dict[str, Any]] = {}
        for row in payload:
            if isinstance(row, dict) and "window_id" in row:
                try:
                    out[int(row["window_id"])] = row
                except (TypeError, ValueError):
                    pass
        return out

    @staticmethod
    def _parse_mapping(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return {}
        try:
            parsed = ast.literal_eval(str(value))
            return parsed if isinstance(parsed, dict) else {}
        except (SyntaxError, ValueError):
            return {}

    @staticmethod
    def _family(annotation: dict[str, Any], label: int) -> str:
        if not label:
            return "clean"
        types = annotation.get("anomaly_types") or []
        return str(types[0]) if types else "unknown"

    @staticmethod
    def _targets(feature_vector, limit: int = 10) -> list[str]:
        rows = (feature_vector.node_deltas or {}).get("top_degree_increase", []) or []
        return [str(x["node"]) for x in rows[:limit] if "node" in x]

    @staticmethod
    def _decision_from_control(window_id: int, control: dict[str, Any], targets: list[str]) -> ActionDecision:
        return ActionDecision(
            window_id=int(window_id),
            action=control["action"],
            targets=list(targets),
            parameters=dict(control.get("parameters") or {}),
            reason=f"research_control={control['name']}",
            confidence=1.0,
            source="research_control",
        )

    def _baseline_states(self, feature_vectors, anomaly_config: dict[str, Any]) -> dict[int, dict]:
        from app.anomaly.engine import AnomalyEngine

        engine = AnomalyEngine(anomaly_config)
        states: dict[int, dict] = {}
        for fv in feature_vectors:
            states[int(fv.window_id)] = engine.snapshot()
            engine.process(fv)
        return states

    def _make_engine(self, sna_engine, extractor, anomaly_config, mitigation_config):
        from app.anomaly.engine import AnomalyEngine

        evaluator = MitigationEvaluator(
            sna_engine,
            extractor,
            AnomalyEngine(anomaly_config),
            mitigation_config,
        )
        return MitigationEngine(evaluator, mitigation_config)

    def _load_agentic_rows(self) -> pd.DataFrame:
        path = Path(self.artifacts.run_dir) / "agentic" / "agentic_decisions.csv"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path)

    def run(
        self,
        *,
        feature_vectors: list,
        snapshots: list,
        events: list,
        risks: list,
        labels: np.ndarray,
        test_idx: Iterable[int],
        sna_engine,
        extractor,
        anomaly_config: dict[str, Any],
        mitigation_config: dict[str, Any],
        agentic_config: dict[str, Any],
    ) -> dict[str, Any]:
        annotations = self._annotations_from_artifacts(self.artifacts)
        indices, sample_roles = LocalAgenticEvaluator._choose_indices(
            events,
            labels,
            np.asarray(list(test_idx), dtype=int),
            self.sample_size,
            annotations=annotations,
        )

        agentic_df = self._load_agentic_rows()
        if self.require_agentic and agentic_df.empty:
            return {
                "enabled": True,
                "status": "skipped_agentic_artifact_missing",
                "sample_windows": len(indices),
                "fixed_control_count": len(self.fixed_controls),
            }

        sampled_window_ids = [int(feature_vectors[i].window_id) for i in indices]
        if not agentic_df.empty:
            agent_ids = sorted(int(x) for x in agentic_df["window_id"].tolist())
            if sorted(sampled_window_ids) != agent_ids:
                raise RuntimeError(
                    "Agentic/control sample mismatch: deterministic controls must use exactly "
                    "the same sampled windows as the agentic run."
                )

        baseline_states = self._baseline_states(feature_vectors, anomaly_config)
        engine = self._make_engine(
            sna_engine, extractor, anomaly_config, mitigation_config
        )

        rows: list[dict[str, Any]] = []

        # 1) Original deterministic fallback policy used by the baseline agent path.
        for idx in indices:
            fv = feature_vectors[idx]
            event = events[idx]
            risk = risks[idx]
            decision = decide_fallback(event, risk, fv.node_deltas)
            result = engine.evaluate(
                primary_decision=decision,
                snapshot=snapshots[idx],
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
            from app.research.integrated_quality import strict_counterfactual_status
            cf_status = strict_counterfactual_status(rec, minimum_score=float(mitigation_config.get("accept_threshold", 0.05)))
            rec.update({"cf_raw_accepted": cf_status["raw_accepted"], "cf_evaluated": cf_status["counterfactual_evaluated"], "cf_strict_verified_accept": cf_status["strict_verified_accept"]})
            rows.append({
                "window_id": int(fv.window_id),
                "label": int(labels[idx]),
                "family": self._family(annotations.get(int(fv.window_id), {}), int(labels[idx])),
                "sample_role": sample_roles.get(idx, "unspecified"),
                "approach": "deterministic_fallback",
                "policy": "traditional_fallback_policy",
                **rec,
            })

        # 2) Fixed, auditable research policies. These are controls, not learned policy selection.
        for idx in indices:
            fv = feature_vectors[idx]
            event = events[idx]
            risk = risks[idx]
            targets = self._targets(fv)
            for control in self.fixed_controls:
                decision = self._decision_from_control(fv.window_id, control, targets)
                result = engine.evaluate(
                    primary_decision=decision,
                    snapshot=snapshots[idx],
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
                from app.research.integrated_quality import strict_counterfactual_status
                cf_status = strict_counterfactual_status(rec, minimum_score=float(mitigation_config.get("accept_threshold", 0.05)))
                rows.append({
                    "window_id": int(fv.window_id),
                    "label": int(labels[idx]),
                    "family": self._family(annotations.get(int(fv.window_id), {}), int(labels[idx])),
                    "sample_role": sample_roles.get(idx, "unspecified"),
                    "approach": "fixed_policy",
                    "policy": control["name"],
                    **rec,
                    "cf_raw_accepted": cf_status["raw_accepted"],
                    "cf_evaluated": cf_status["counterfactual_evaluated"],
                    "cf_strict_verified_accept": cf_status["strict_verified_accept"],
                })

        # 3) LM-selected intervention is copied from the actual agentic artifact;
        # no new LLM call is made here, preserving the exact agentic decisions.
        if not agentic_df.empty:
            for _, row in agentic_df.iterrows():
                cf = self._parse_mapping(row.get("counterfactual"))
                decision = self._parse_mapping(row.get("decision"))
                from app.research.integrated_quality import strict_counterfactual_status
                cf_status = strict_counterfactual_status(cf, minimum_score=float(mitigation_config.get("accept_threshold", 0.05)))
                rows.append({
                    "window_id": int(row["window_id"]),
                    "label": int(row["label"]),
                    "family": self._family(
                        annotations.get(int(row["window_id"]), {}),
                        int(row["label"]),
                    ),
                    "sample_role": row.get("sample_role"),
                    "approach": "lm_selected",
                    "policy": decision.get("action", "UNKNOWN"),
                    "action": decision.get("action"),
                    "accepted": cf.get("accepted"),
                    "baseline_score": cf.get("baseline_score", row.get("anomaly_score")),
                    "counterfactual_score": cf.get("counterfactual_score"),
                    "reduction": cf.get("reduction"),
                    "reduction_ratio": cf.get("reduction_ratio"),
                    "reduction_pct": cf.get("reduction_pct"),
                    "intervention_cost": cf.get("intervention_cost"),
                    "mitigation_score": cf.get("mitigation_score"),
                    "cf_evaluated": cf.get("cf_evaluated", False),
                    "source": "lm_studio",
                    "cf_raw_accepted": cf_status["raw_accepted"],
                    "cf_strict_verified_accept": cf_status["strict_verified_accept"],
                })

        df = pd.DataFrame(rows)
        self.artifacts.write_dataframe("mitigation_comparison.csv", df, "mitigation_comparison")
        if not df.empty:
            accounting = (
                df.groupby(["approach", "policy"], dropna=False)
                .agg(
                    decisions_n=("window_id", "count"),
                    raw_accepted_n=("cf_raw_accepted", "sum"),
                    counterfactual_evaluated_n=("cf_evaluated", "sum"),
                    strict_verified_accept_n=("cf_strict_verified_accept", "sum"),
                )
                .reset_index()
            )
            accounting["accepted_without_counterfactual_n"] = accounting["raw_accepted_n"] - accounting["counterfactual_evaluated_n"]
            accounting["strict_acceptance_rate_all_decisions"] = accounting["strict_verified_accept_n"] / accounting["decisions_n"].replace(0, np.nan)
            accounting["counterfactual_evaluation_coverage"] = accounting["counterfactual_evaluated_n"] / accounting["decisions_n"].replace(0, np.nan)
            self.artifacts.write_dataframe("mitigation_acceptance_accounting.csv", accounting, "mitigation_comparison")
            accounting_records = []
            for accounting_row in accounting.to_dict(orient="records"):
                normalized = {}
                for key, value in accounting_row.items():
                    try:
                        import pandas as _pd
                        normalized[key] = None if _pd.isna(value) else (value.item() if hasattr(value, "item") else value)
                    except Exception:
                        normalized[key] = value
                accounting_records.append(normalized)
            self.artifacts.write_json("mitigation_acceptance_accounting.json", {
                "status": "complete",
                "counts_by_approach_policy": accounting_records,
                "semantics": {
                    "raw_accepted_n": "raw action/evaluator acceptance; it is not strict counterfactual verification",
                    "counterfactual_evaluated_n": "decisions for which a counterfactual evaluation was recorded",
                    "strict_verified_accept_n": "evaluated, non-NO_ACTION decisions with finite post-score, positive reduction, and mitigation_score at or above configured acceptance threshold",
                    "not_a_claim_of_observed_harm_reduction": True,
                },
            }, "mitigation_comparison")

        cf_df = df[df["cf_evaluated"].fillna(False).astype(bool)].copy()
        if not cf_df.empty:
            cf_df["harm"] = cf_df["reduction_pct"].astype(float) < 0
            summary = (
                cf_df.groupby(["approach", "policy"], dropna=False)
                .agg(
                    n=("window_id", "count"),
                    accepted_rate=("accepted", "mean"),
                    raw_accepted_n=("cf_raw_accepted", "sum"),
                    cf_evaluated_n=("cf_evaluated", "sum"),
                    strict_verified_accept_n=("cf_strict_verified_accept", "sum"),
                    strict_verified_accept_rate=("cf_strict_verified_accept", "mean"),
                    mean_reduction_pct=("reduction_pct", "mean"),
                    median_reduction_pct=("reduction_pct", "median"),
                    harm_rate=("harm", "mean"),
                    mean_intervention_cost=("intervention_cost", "mean"),
                )
                .reset_index()
                .sort_values(["approach", "mean_reduction_pct"], ascending=[True, False])
            )
            family = (
                cf_df[cf_df["label"] == 1]
                .groupby(["approach", "policy", "family"], dropna=False)
                .agg(
                    n=("window_id", "count"),
                    accepted_rate=("accepted", "mean"),
                    mean_reduction_pct=("reduction_pct", "mean"),
                    median_reduction_pct=("reduction_pct", "median"),
                    harm_rate=("harm", "mean"),
                )
                .reset_index()
            )
        else:
            summary = pd.DataFrame()
            family = pd.DataFrame()

        self.artifacts.write_dataframe(
            "mitigation_comparison_summary.csv", summary, "mitigation_comparison"
        )
        self.artifacts.write_dataframe(
            "mitigation_comparison_family.csv", family, "mitigation_comparison"
        )

        # Descriptive only; labels are never used to choose an action.
        return {
            "enabled": True,
            "status": "complete",
            "sample_windows": len(indices),
            "sample_positive_count": int(sum(int(labels[i]) == 1 for i in indices)),
            "sample_negative_count": int(sum(int(labels[i]) == 0 for i in indices)),
            "fixed_control_count": len(self.fixed_controls),
            "agentic_available": not agentic_df.empty,
            "agentic_sample_matches": sorted(sampled_window_ids) == sorted(
                int(x) for x in agentic_df["window_id"].tolist()
            ) if not agentic_df.empty else False,
            "counterfactual_rows": int(len(cf_df)),
            "labels_used_for_policy_selection": False,
            "live_graph_mutation": False,
            "database_write": False,
        }

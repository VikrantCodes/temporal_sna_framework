"""Integrated collective-state experiment runner.

This module connects the already-implemented evidence/state/controller abstractions
with the v5 research run. It is research-only: the LM is local-only, the existing
MitigationEngine evaluates actions on graph copies, and the controller never
executes accepted actions against a live or persistent graph.

Ground-truth labels are used only by the *outer evaluation harness* to select a
stratified sample and calculate outcomes. Labels are never inserted into the
CollectiveState given to the decision policy or LM reasoner.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from app.agent.action_schema import ActionDecision
from app.agent.lm_studio_client import LMStudioClient
from app.anomaly.engine import AnomalyEngine
from app.mitigation import MitigationEngine, MitigationEvaluator
from app.research.action_selection import ActionCandidate
from app.research.agentic import LocalAgenticEvaluator
from app.research.controller import CollectiveDecisionController
from app.research.decision_policy import MITIGATE, DEFER, NO_ACTION, MITIGATE_PROPOSED
from app.research.decision_sensitivity import sweep_policy_states
from app.research.evidence import DetectorEvidence
from app.research.evidence_fusion import EvidenceFusion
from app.research.score_normalizer import TrainingPercentileNormalizer
from app.research.state import CollectiveState
from app.research.state_memory import StateMemory


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class LMStudioCollectiveReasoner:
    """Local-only reasoner that can select only a supplied candidate ID."""

    def __init__(self, config: Mapping[str, Any] | None = None, *, client: Any = None):
        cfg = dict(config or {})
        base_url = str(cfg.get("base_url", "http://127.0.0.1:1234"))
        if urlparse(base_url).hostname not in _LOCAL_HOSTS:
            raise ValueError(f"Collective reasoning is local-only; refusing endpoint {base_url!r}")
        if not bool(cfg.get("enabled", True)):
            raise ValueError("LM Studio collective reasoner is not enabled")
        self.client = client or LMStudioClient({
            "enabled": True,
            "base_url": base_url,
            "model": str(cfg.get("model", "")),
            "timeout_seconds": float(cfg.get("timeout_seconds", 120)),
            "temperature": float(cfg.get("temperature", 0.1)),
            "max_tokens": int(cfg.get("max_tokens", 400)),
        })
        self.calls = 0
        self.successes = 0
        self.failures = 0

    @staticmethod
    def _parse_json(raw: str | None) -> dict[str, Any]:
        if not raw:
            raise ValueError("LM Studio returned an empty response")
        text = str(raw).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            # Restrict extraction to one JSON object; do not trust prose as an action.
            left, right = text.find("{"), text.rfind("}")
            if left < 0 or right <= left:
                raise ValueError("LM response did not contain a JSON object") from exc
            data = json.loads(text[left:right + 1])
        if not isinstance(data, dict):
            raise ValueError("LM response must be a JSON object")
        return data

    def select_action(self, state: CollectiveState, candidates: list[ActionCandidate]) -> str:
        candidate_payload = [
            {
                "candidate_id": c.candidate_id,
                "action": c.action,
                "targets": list(c.targets),
                "parameters": dict(c.parameters),
                "reason": c.reason,
                "estimated_cost": c.estimated_cost,
            }
            for c in candidates
        ]
        allowed_ids = {c.candidate_id for c in candidates}
        system = (
            "You are a local research decision component for temporal-network monitoring. "
            "Use only the supplied state and candidate catalog. Do not invent actions, targets, "
            "parameters, scores, or ground-truth labels. Counterfactual verification is performed "
            "after your selection. Choose the NO_ACTION candidate when no intervention is justified. "
            "Respond with exactly one JSON object: {\"candidate_id\": \"<one supplied ID>\", "
            "\"rationale\": \"brief evidence-grounded explanation\"}."
        )
        state_payload = state.to_dict()
        user = json.dumps(
            {"collective_state": state_payload, "candidate_actions": candidate_payload,
             "valid_candidate_ids": sorted(allowed_ids)},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        self.calls += 1
        raw = self.client.chat(system, user)
        try:
            result = self._parse_json(raw)
            candidate_id = result.get("candidate_id")
            if not isinstance(candidate_id, str) or candidate_id not in allowed_ids:
                raise ValueError("LM selected a candidate ID outside the allowed catalog")
            self.successes += 1
            rationale = result.get("rationale", "")
            return {"candidate_id": candidate_id, "rationale": str(rationale)[:500]}
        except Exception:
            self.failures += 1
            raise

    def stats(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "successes": self.successes,
            "failures": self.failures,
            "success_rate": self.successes / self.calls if self.calls else None,
        }


class ExistingCounterfactualVerifier:
    """Verify one candidate with the existing MitigationEngine on a graph copy."""

    def __init__(
        self,
        *,
        feature_vectors,
        snapshots,
        events,
        risks,
        sna_engine,
        extractor,
        anomaly_config: dict[str, Any],
        mitigation_config: dict[str, Any],
    ):
        self.feature_vectors = list(feature_vectors)
        self.snapshots = list(snapshots)
        self.events = list(events)
        self.risks = list(risks)
        self.index_by_window = {int(fv.window_id): i for i, fv in enumerate(self.feature_vectors)}
        if not (len(self.feature_vectors) == len(self.snapshots) == len(self.events) == len(self.risks)):
            raise ValueError("feature vectors, snapshots, events and risks must have equal lengths")

        # Reconstruct state immediately before each window; this is the same
        # state convention used by the existing agentic and mitigation studies.
        replay_engine = AnomalyEngine(anomaly_config)
        self.baseline_states: dict[int, dict] = {}
        for fv in self.feature_vectors:
            self.baseline_states[int(fv.window_id)] = replay_engine.snapshot()
            replay_engine.process(fv)

        evaluator = MitigationEvaluator(
            sna_engine,
            extractor,
            AnomalyEngine(anomaly_config),
            mitigation_config,
        )
        self.engine = MitigationEngine(evaluator, mitigation_config)

    def verify_action(self, state: CollectiveState, candidate: ActionCandidate) -> Mapping[str, Any]:
        if candidate.action == "NO_ACTION":
            return {"accepted": None, "cf_evaluated": False, "reason": "no_action_candidate"}
        idx = self.index_by_window.get(int(state.window_id))
        if idx is None:
            raise KeyError(f"no graph snapshot available for window {state.window_id}")

        fv, snapshot, event, risk = (
            self.feature_vectors[idx], self.snapshots[idx], self.events[idx], self.risks[idx]
        )
        decision = ActionDecision(
            window_id=int(state.window_id),
            action=str(candidate.action),
            targets=list(candidate.targets),
            parameters=dict(candidate.parameters),
            reason=f"collective_controller:{candidate.candidate_id}",
            confidence=1.0,
            source="collective_controller",
        )
        result = self.engine.evaluate(
            primary_decision=decision,
            snapshot=snapshot,
            baseline_event=event,
            baseline_sna_metrics={
                "num_nodes": fv.meta.get("num_nodes", snapshot.num_nodes),
                "num_edges": fv.meta.get("num_edges", snapshot.num_edges),
            },
            baseline_state=self.baseline_states[int(state.window_id)],
            risk=risk,
            fallback_decisions=[],
        )
        payload = result.to_dict()
        # A skipped CF is not evidence of acceptance, even if the legacy result
        # object uses accepted=True for skip/no-op semantics.
        if not result.cf_evaluated:
            payload["accepted"] = None
        payload["graph_copy_only"] = True
        payload["execution_performed"] = False
        payload["acceptance_basis"] = "existing_mitigation_engine_score_reduction_minus_cost"
        payload["interpretation"] = "counterfactual score/cost criterion only; not proof of anomaly correctness or real-world benefit"
        payload["ground_truth_used_for_acceptance"] = False
        return payload


class CollectiveControllerExperiment:
    """Build state for a held-out sample, run the controller, and write audit data."""

    def __init__(self, config: Mapping[str, Any], artifact_manager):
        self.config = dict(config or {})
        self.artifacts = artifact_manager

    @staticmethod
    def _annotation_map(annotations: list[dict[str, Any]] | None) -> dict[int, dict[str, Any]]:
        out = {}
        for row in annotations or []:
            if isinstance(row, dict) and row.get("window_id") is not None:
                try:
                    out[int(row["window_id"])] = row
                except (TypeError, ValueError):
                    continue
        return out

    @staticmethod
    def _targets(feature_vector, snapshot, limit: int = 10) -> list[str]:
        deltas = feature_vector.node_deltas or {}
        out: list[str] = []
        actual_nodes = {str(node) for node in snapshot.graph.nodes()}
        for key in ("top_degree_increase", "top_pagerank_increase", "top_betweenness_increase"):
            for item in deltas.get(key, []) or []:
                if not isinstance(item, dict) or item.get("node") is None:
                    continue
                node = str(item["node"])
                if node in actual_nodes and node not in out:
                    out.append(node)
                    if len(out) >= limit:
                        return out
        return out

    @staticmethod
    def _finite_float(value: Any) -> float | None:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        return out if math.isfinite(out) else None

    def _evidence_for_window(
        self,
        i: int,
        *,
        evidence_window_id: int,
        detector_scores: Mapping[str, np.ndarray],
        detector_decisions: Mapping[str, np.ndarray],
        detector_thresholds: Mapping[str, float | None],
        detector_families: Mapping[str, str],
        detector_status: Mapping[str, str],
        normalizers: Mapping[str, TrainingPercentileNormalizer],
    ) -> tuple[DetectorEvidence, ...]:
        out: list[DetectorEvidence] = []
        roster = sorted(set(detector_families) | set(detector_scores) | set(detector_status))
        for name in roster:
            family = str(detector_families.get(name, name.split(".", 1)[0]))
            status = str(detector_status.get(name, "unavailable"))
            raw_array = detector_scores.get(name)
            if status in {"disabled", "failed", "unavailable"} or raw_array is None or i >= len(raw_array):
                out.append(DetectorEvidence.unavailable(evidence_window_id, name, family, status if status != "complete" else "missing_score_array"))
                continue
            raw = self._finite_float(raw_array[i])
            if raw is None:
                out.append(DetectorEvidence.unavailable(evidence_window_id, name, family, "non_finite_score_or_warmup"))
                continue
            normalizer = normalizers.get(name)
            norm = normalizer.transform_one(raw) if normalizer is not None and normalizer.is_fitted else None
            decision = None
            d_arr = detector_decisions.get(name)
            if d_arr is not None and i < len(d_arr):
                try:
                    d_value = float(d_arr[i])
                    if math.isfinite(d_value):
                        decision = bool(int(d_value))
                except (TypeError, ValueError):
                    decision = None
            out.append(DetectorEvidence(
                window_id=evidence_window_id,
                model_name=name,
                family=family,
                raw_score=raw,
                normalized_score=norm,
                decision=decision,
                threshold=detector_thresholds.get(name),
                confidence=None,
                calibration_status=("training_reference_percentile" if norm is not None else "uncalibrated"),
                score_comparable=norm is not None,
                supporting_features={},
                available=True,
                reason=None if norm is not None else "score_available_but_not_comparable",
                metadata={"detector_status": status},
            ))
        return tuple(out)

    def _build_state(
        self,
        i: int,
        *,
        feature_vectors,
        snapshots,
        sna_features,
        events,
        risks,
        detector_scores,
        detector_decisions,
        detector_thresholds,
        detector_families,
        detector_status,
        normalizers,
        action_config,
    ) -> CollectiveState:
        fv, snapshot, sna, event, risk = (
            feature_vectors[i], snapshots[i], sna_features[i], events[i], risks[i]
        )
        evidence = self._evidence_for_window(
            i,
            evidence_window_id=int(fv.window_id),
            detector_scores=detector_scores,
            detector_decisions=detector_decisions,
            detector_thresholds=detector_thresholds,
            detector_families=detector_families,
            detector_status=detector_status,
            normalizers=normalizers,
        )
        risk_dict = risk.to_dict() if hasattr(risk, "to_dict") else dict(risk)
        sna_dict = sna.to_dict() if hasattr(sna, "to_dict") else {}
        meta = dict(fv.meta or {})
        graph_context = {
            **meta,
            "num_nodes": int(snapshot.num_nodes),
            "num_edges": int(snapshot.num_edges),
            "event_count": int(snapshot.event_count),
            "mode": str(snapshot.mode),
        }
        target_limit = int(action_config.get("max_targets", 10))
        targets = self._targets(fv, snapshot, max(1, target_limit))
        action_catalog = action_config.get("catalog")
        mitigation_context = {"target_candidates": targets}
        if isinstance(action_catalog, list):
            mitigation_context["admissible_actions"] = action_catalog
        return CollectiveState(
            window_id=int(fv.window_id),
            timestamp=fv.end_time.isoformat() if hasattr(fv.end_time, "isoformat") else str(fv.end_time),
            temporal_context=dict(fv.scalars or {}),
            graph_context=graph_context,
            sna_context=sna_dict,
            detector_evidence=evidence,
            anomaly_characteristics={
                "score": float(event.score),
                "sources": list(event.sources),
                "level": event.level,
                "risk_label_from_detector": event.risk,
                "top_features": list(event.top_features[:8]),
                "affected_nodes": list(event.affected_nodes[:10]),
                "per_detector": (event.details or {}).get("per_detector", {}),
            },
            risk_state=risk_dict,
            uncertainty_state={
                "uncalibrated_detector_count": sum(1 for e in evidence if e.available and not e.score_comparable),
                "missing_detector_count": sum(1 for e in evidence if not e.available),
            },
            history_state={},
            mitigation_context=mitigation_context,
            metadata={"source": "research_collective_state", "benchmark_labels_excluded": True},
        )

    @staticmethod
    def _summary_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        frame = pd.DataFrame(rows)
        if frame.empty:
            return {"n": 0}
        output: dict[str, Any] = {"n": int(len(frame)), "actions_executed": False}
        labels = pd.to_numeric(frame.get("label", pd.Series(dtype=float)), errors="coerce")
        policy_decisions = frame["policy_decision"].astype(str)
        final_decisions = frame["final_decision"].astype(str)
        for label, label_name in ((0, "clean"), (1, "anomalous")):
            subset = frame[labels == label]
            output[f"n_{label_name}"] = int(len(subset))
            if len(subset):
                policy_subset = subset["policy_decision"].astype(str)
                action_proposed = subset.get("action_proposed", subset.get("attempted_intervention", pd.Series(False, index=subset.index))).astype(bool)
                output[f"policy_gate_pass_rate_{label_name}"] = float((policy_subset == MITIGATE).mean())
                output[f"accepted_mitigation_proposal_rate_{label_name}"] = float((subset["final_decision"].astype(str) == MITIGATE_PROPOSED).mean())
                output[f"action_proposal_rate_{label_name}"] = float(action_proposed.mean())
                output[f"defer_rate_{label_name}"] = float((policy_subset == DEFER).mean())
                output[f"no_action_rate_{label_name}"] = float((policy_subset == NO_ACTION).mean())
                output[f"action_execution_rate_{label_name}"] = float(subset["execution_performed"].astype(bool).mean())
        evaluated = frame[frame["cf_evaluated"].astype(bool)] if "cf_evaluated" in frame else pd.DataFrame()
        if len(evaluated):
            reductions = pd.to_numeric(evaluated["reduction_pct"], errors="coerce")
            ratios = pd.to_numeric(evaluated["reduction_ratio"], errors="coerce")
            accepted = evaluated["accepted"].map(lambda x: x if isinstance(x, bool) else None).dropna()
            output["counterfactual_n"] = int(len(evaluated))
            output["counterfactual_accepted_rate"] = float(accepted.mean()) if len(accepted) else None
            output["counterfactual_mean_reduction_pct"] = float(reductions.mean()) if reductions.notna().any() else None
            output["counterfactual_median_reduction_pct"] = float(reductions.median()) if reductions.notna().any() else None
            output["counterfactual_negative_reduction_rate"] = float((ratios < 0).mean()) if ratios.notna().any() else None
        output["action_counts"] = dict(Counter(str(x) for x in frame["selected_action_name"].dropna()))
        output["final_decision_counts"] = dict(Counter(str(x) for x in final_decisions.dropna()))
        output["policy_decision_counts"] = dict(Counter(str(x) for x in policy_decisions.dropna()))
        output["counterfactual_acceptance_is_not_correctness_evidence"] = True
        return output

    def run(
        self,
        *,
        feature_vectors,
        snapshots,
        sna_features,
        events,
        risks,
        labels,
        train_reference_idx,
        test_idx,
        annotations,
        validation_idx=None,
        detector_scores: Mapping[str, np.ndarray],
        detector_decisions: Mapping[str, np.ndarray],
        detector_thresholds: Mapping[str, float | None],
        detector_families: Mapping[str, str],
        detector_status: Mapping[str, str],
        builder,
        anomaly_config: dict[str, Any],
        mitigation_config: dict[str, Any],
    ) -> dict[str, Any]:
        if not events or not risks:
            return {"enabled": True, "status": "skipped_traditional_state_unavailable"}
        cfg = self.config
        labels_array = None if labels is None else np.asarray(labels, dtype=float)
        ann_map = self._annotation_map(annotations)
        sample_size = int(cfg.get("sample_size", 24))
        sample_partition = str(cfg.get("sample_partition", "test")).lower()
        if sample_partition not in {"validation", "test"}:
            raise ValueError("collective_controller.sample_partition must be 'validation' or 'test'")
        chosen_partition = validation_idx if sample_partition == "validation" else test_idx
        if chosen_partition is None:
            if sample_partition == "validation":
                raise ValueError("sample_partition='validation' requires validation_idx from the orchestrator")
            chosen_partition = test_idx
        valid_partition = np.asarray([
            int(i) for i in chosen_partition
            if labels_array is None or np.isfinite(labels_array[int(i)])
        ], dtype=int)
        if labels_array is None:
            # Label-free plumbing smoke runs choose windows chronologically. This
            # sample is for integration validation only, not a metric benchmark.
            if sample_size <= 0 or len(valid_partition) <= sample_size:
                indices = valid_partition.tolist()
            elif sample_size == 1:
                indices = [int(valid_partition[len(valid_partition) // 2])]
            else:
                positions = np.linspace(0, len(valid_partition) - 1, sample_size).round().astype(int)
                indices = list(dict.fromkeys(int(valid_partition[pos]) for pos in positions))
            roles = {i: "unlabeled_spread" for i in indices}
        elif sample_size <= 0:
            indices = valid_partition.tolist()
            roles = {i: f"full_{sample_partition}" for i in indices}
        else:
            # Labels are used only by the outer evaluation harness to select a
            # balanced sample; they are never inserted into CollectiveState.
            indices, roles = LocalAgenticEvaluator._choose_indices(
                events, labels_array, valid_partition, sample_size, annotations=ann_map
            )
        if not indices:
            return {"enabled": True, "status": f"skipped_empty_{sample_partition}_sample"}

        normalizers: dict[str, TrainingPercentileNormalizer] = {}
        train_idx = np.asarray([int(i) for i in train_reference_idx if 0 <= int(i) < len(feature_vectors)], dtype=int)
        for name, scores in detector_scores.items():
            score_array = np.asarray(scores, dtype=float)
            if len(score_array) != len(feature_vectors):
                raise ValueError(f"detector score length mismatch for {name}: {len(score_array)} != {len(feature_vectors)}")
            norm = TrainingPercentileNormalizer(min_reference_samples=4)
            reference = score_array[train_idx] if len(train_idx) else np.asarray([], dtype=float)
            try:
                norm.fit(reference)
                normalizers[name] = norm
            except ValueError:
                # Keep the raw detector evidence but don't call it comparable.
                normalizers[name] = norm

        reasoner_cfg = dict(cfg.get("reasoner", {}))
        reasoner = LMStudioCollectiveReasoner(reasoner_cfg) if reasoner_cfg.get("enabled", False) else None
        memory_path = self.artifacts.stage_dir("collective_controller") / "state_memory.jsonl"
        memory = StateMemory(memory_path, max_records=int(cfg.get("memory_max_records", 10000)))
        verifier = None
        if bool(cfg.get("counterfactual_verification", True)):
            verifier = ExistingCounterfactualVerifier(
                feature_vectors=feature_vectors,
                snapshots=snapshots,
                events=events,
                risks=risks,
                sna_engine=builder.sna,
                extractor=builder.features,
                anomaly_config=anomaly_config,
                mitigation_config=mitigation_config,
            )

        controller = CollectiveDecisionController(
            fusion=EvidenceFusion(cfg.get("fusion_weights")),
            config={
                "decision_policy": cfg.get("decision_policy", {}),
                "action_selection": cfg.get("action_selection", {}),
                "memory_max_records": int(cfg.get("memory_max_records", 10000)),
            },
            reasoner=reasoner,
            verifier=verifier,
            memory=memory,
        )

        state_records: list[dict[str, Any]] = []
        decision_rows: list[dict[str, Any]] = []
        states_for_sensitivity: list[CollectiveState] = []
        sensitivity_labels: dict[int, int | None] = {}
        sensitivity_evaluation: dict[int, dict[str, Any]] = {}
        for idx in indices:
            state = self._build_state(
                idx,
                feature_vectors=feature_vectors,
                snapshots=snapshots,
                sna_features=sna_features,
                events=events,
                risks=risks,
                detector_scores=detector_scores,
                detector_decisions=detector_decisions,
                detector_thresholds=detector_thresholds,
                detector_families=detector_families,
                detector_status=detector_status,
                normalizers=normalizers,
                action_config=cfg.get("action_selection", {}),
            )
            # Make the history visible in both the persisted state artifact and
            # the exact state sent to the reasoner. Controller.process refreshes
            # these same fields before policy evaluation.
            history_state = dict(state.history_state)
            history_state["controller_recent_outcomes"] = memory.recent(
                limit=5, before_window_id=state.window_id
            )
            history_state["controller_action_statistics"] = memory.action_statistics()
            state = replace(state, history_state=history_state)
            state = state.with_fusion(controller.fusion.combine(state.detector_evidence, window_id=state.window_id))
            state_records.append(state.to_dict())
            states_for_sensitivity.append(state)
            result = controller.process(state)
            label = int(labels_array[idx]) if labels_array is not None and np.isfinite(labels_array[idx]) else None
            annotation = ann_map.get(int(state.window_id), {})
            anomaly_types = annotation.get("anomaly_types") or []
            selected = result.selected_action or {}
            cf = result.counterfactual or {}
            action_name = selected.get("action")
            action_proposed = bool(action_name and action_name != "NO_ACTION")
            label_value = int(label) if label is not None else None
            sensitivity_labels[int(state.window_id)] = label_value
            sensitivity_evaluation[int(state.window_id)] = {
                "label": label_value,
                "family": str(anomaly_types[0]) if anomaly_types else ("clean" if label == 0 else ("unknown" if label == 1 else "unlabeled")),
                "sample_role": roles.get(idx, "unspecified"),
                "sample_partition": sample_partition,
                "run_id": self.artifacts.run_id,
            }
            decision_rows.append({
                "window_id": int(state.window_id),
                "run_id": self.artifacts.run_id,
                "sample_partition": sample_partition,
                # Label/family are evaluation-only columns. They are never fields of CollectiveState.
                "label": label,
                "family": str(anomaly_types[0]) if anomaly_types else ("clean" if label == 0 else ("unknown" if label == 1 else "unlabeled")),
                "sample_role": roles.get(idx, "unspecified"),
                "fused_score": state.fused_evidence.comparable_score_mean if state.fused_evidence else None,
                "decision_agreement": state.fused_evidence.decision_agreement if state.fused_evidence else None,
                "risk_score": state.risk_state.get("risk_score"),
                "risk_level": state.risk_state.get("risk_level"),
                "policy_decision": result.policy_decision.get("decision"),
                "policy_reason": result.policy_decision.get("reason"),
                "final_decision": result.final_decision,
                "status": result.status,
                "selected_action_name": action_name,
                "policy_gate_passed": result.policy_decision.get("decision") == MITIGATE,
                "mitigation_proposed": result.final_decision == MITIGATE_PROPOSED,
                "action_proposed": action_proposed,
                # Backward-compatible alias: this is a proposal/counterfactual attempt, never an execution.
                "attempted_intervention": action_proposed,
                "selected_action": dict(selected) if selected else None,
                "counterfactual": dict(cf) if cf else None,
                "cf_evaluated": bool(cf.get("cf_evaluated", False)),
                "accepted": cf.get("accepted"),
                "reduction_pct": cf.get("reduction_pct"),
                "reduction_ratio": cf.get("reduction_ratio"),
                "mitigation_score": cf.get("mitigation_score"),
                "intervention_cost": cf.get("intervention_cost"),
                "execution_performed": bool(result.execution_performed),
            })

        state_dir = self.artifacts.stage_dir("collective_controller")
        self.artifacts.write_jsonl("collective_states.jsonl", state_records, "collective_controller")
        decisions_df = pd.DataFrame(decision_rows)
        self.artifacts.write_dataframe("collective_decisions.csv", decisions_df, "collective_controller")

        sensitivity_status: dict[str, Any] = {"enabled": False, "status": "disabled"}
        sensitivity_cfg = dict(cfg.get("decision_sensitivity", {}))
        if sensitivity_cfg.get("enabled", False):
            per_window, sensitivity_summary, cf_panel = sweep_policy_states(
                states_for_sensitivity,
                labels_by_window=sensitivity_labels,
                evaluation_by_window=sensitivity_evaluation,
                base_policy=cfg.get("decision_policy", {}),
                grid=sensitivity_cfg.get("grid"),
                verifier=verifier,
                counterfactual_action=sensitivity_cfg.get("counterfactual_action"),
            )
            for row in per_window:
                row["run_id"] = self.artifacts.run_id
                row["sample_partition"] = sample_partition
            for row in sensitivity_summary:
                row["run_id"] = self.artifacts.run_id
                row["sample_partition"] = sample_partition
            for row in cf_panel:
                row["run_id"] = self.artifacts.run_id
                row["sample_partition"] = sample_partition
            self.artifacts.write_dataframe(
                "decision_sensitivity/decision_sensitivity_per_window.csv", pd.DataFrame(per_window), "collective_controller"
            )
            self.artifacts.write_dataframe(
                "decision_sensitivity/decision_sensitivity_summary.csv", pd.DataFrame(sensitivity_summary), "collective_controller"
            )
            self.artifacts.write_jsonl(
                "decision_sensitivity/counterfactual_panel.jsonl", cf_panel, "collective_controller"
            )
            policy_meta = {
                "enabled": True,
                "status": "complete",
                "protocol": "collective_policy_sensitivity_v1",
                "run_id": self.artifacts.run_id,
                "sample_partition": sample_partition,
                "policy_variant_count": len(sensitivity_summary) and len({r["policy_id"] for r in sensitivity_summary}) or 0,
                "state_count": len(states_for_sensitivity),
                "per_window_decision_rows": len(per_window),
                "counterfactual_panel_windows": len(cf_panel),
                "fixed_counterfactual_action": dict(sensitivity_cfg.get("counterfactual_action") or {"action": "EDGE_DOWNWEIGHTING", "parameters": {"factor": 0.5}}),
                "labels_used_for_policy_decisions": False,
                "labels_joined_after_policy_and_counterfactual_selection": True,
                "actions_executed": False,
                "threshold_selection_automatic": False,
                "counterfactual_acceptance_is_not_correctness_evidence": True,
                "artifacts": {
                    "per_window": str(state_dir / "decision_sensitivity" / "decision_sensitivity_per_window.csv"),
                    "summary": str(state_dir / "decision_sensitivity" / "decision_sensitivity_summary.csv"),
                    "counterfactual_panel": str(state_dir / "decision_sensitivity" / "counterfactual_panel.jsonl"),
                },
            }
            self.artifacts.write_json("decision_sensitivity/decision_sensitivity.json", policy_meta, "collective_controller")
            sensitivity_status = policy_meta

        summary = {
            "enabled": True,
            "status": "complete",
            "protocol": "collective_state_decision_v2_defer_semantics",
            "sample_partition": sample_partition,
            "sample_size": len(indices),
            "sample_is_stratified_not_population_representative": labels_array is not None and sample_size > 0,
            "labels_excluded_from_collective_state": True,
            "evaluation_labels_available": labels_array is not None,
            "local_only_reasoner": bool(reasoner is not None),
            "reasoner_stats": reasoner.stats() if reasoner is not None else {"enabled": False},
            "counterfactual_verification": verifier is not None,
            "actions_executed": False,
            "final_decision_semantics": {"NO_ACTION": "policy declines to propose an intervention", "DEFER": "abstain; no extra evidence is gathered", "MITIGATE_PROPOSED": "selected candidate passed the configured graph-copy counterfactual criterion; not executed and not proof of anomaly correctness"},
            "normalizers": {k: v.metadata() for k, v in normalizers.items()},
            "metrics": self._summary_metrics(decision_rows),
            "action_by_family": self._family_action_summary(decision_rows),
            "decision_sensitivity": sensitivity_status,
            "artifacts": {
                "states": str(state_dir / "collective_states.jsonl"),
                "decisions": str(state_dir / "collective_decisions.csv"),
                "memory": str(memory_path),
            },
        }
        self.artifacts.write_json("collective_summary.json", summary, "collective_controller")
        return summary

    @staticmethod
    def _family_action_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        df = pd.DataFrame(rows)
        if df.empty:
            return []
        out = []
        for (family, action), group in df.groupby(["family", "selected_action_name"], dropna=False):
            valid_cf = group[group["cf_evaluated"].astype(bool)]
            reductions = pd.to_numeric(valid_cf["reduction_pct"], errors="coerce")
            out.append({
                "family": str(family),
                "action": None if pd.isna(action) else str(action),
                "n": int(len(group)),
                "action_proposal_rate": float(group.get("action_proposed", group["attempted_intervention"]).astype(bool).mean()),
                "action_execution_rate": float(group["execution_performed"].astype(bool).mean()),
                "counterfactual_n": int(len(valid_cf)),
                "mean_reduction_pct": float(reductions.mean()) if reductions.notna().any() else None,
                "accepted_rate": float(valid_cf["accepted"].astype(bool).mean()) if len(valid_cf) else None,
            })
        return out

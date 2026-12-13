"""Coordinator for the post-benchmark research phases.

All phases are optional and additive. They run after the balanced benchmark and
consume the same canonical artifacts without modifying the frozen baseline.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from app.research.agentic import LocalAgenticEvaluator
from app.research.generalization import GeneralizationAudit
from app.research.learned_risk import LearnedRiskExperiment
from app.research.mitigation_comparison import MitigationComparisonExperiment
from app.research.mitigation_policy import OfflineMitigationEvaluator
from app.research.twin_surrogate import TemporalTwinSurrogate
from app.research.collective_runtime import CollectiveControllerExperiment


class RemainingResearchPhases:
    """Run optional research branches with explicit, isolated phase outcomes.

    A failure in one research branch must not prevent the other branches from
    emitting their artifacts and status records. Exceptions are captured as
    ``status=failed`` with traceback diagnostics; they are never converted into
    success and the execution contract will still fail the affected phase.
    """

    def __init__(self, config: dict[str, Any], artifact_manager):
        self.config = config
        self.artifacts = artifact_manager

    def _run_guarded(
        self,
        name: str,
        thunk,
        *,
        enabled: bool,
        artifact_name: str,
        artifact_stage: str,
    ) -> dict[str, Any]:
        import traceback

        try:
            payload = thunk()
            if not isinstance(payload, dict):
                raise TypeError(f"phase returned {type(payload).__name__}, expected dict")
        except Exception as exc:  # keep other independent phases running
            payload = {
                "enabled": bool(enabled),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc(limit=16),
            }
        # This canonical phase artifact is always written, including disabled,
        # pending-input and failed outcomes, so there is one stable audit path.
        self.artifacts.write_json(artifact_name, payload, artifact_stage)
        return payload

    def run(
        self,
        *,
        feature_df,
        feature_vectors,
        snapshots,
        traditional_events,
        traditional_risks,
        labels,
        train_idx,
        val_idx,
        test_idx,
        builder,
        anomaly_config,
        mitigation_config,
        sna_features=None,
        annotations=None,
        train_reference_idx=None,
        detector_scores=None,
        detector_decisions=None,
        detector_thresholds=None,
        detector_families=None,
        detector_status=None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}

        risk_cfg = self.config.get("risk_learning", {}) or {}
        out["risk_learning"] = self._run_guarded(
            "risk_learning",
            lambda: LearnedRiskExperiment(risk_cfg).run(feature_df, train_idx, val_idx, test_idx),
            enabled=bool(risk_cfg.get("enabled", False)),
            artifact_name="risk_learning.json",
            artifact_stage="risk_learning",
        )

        mit_cfg = self.config.get("mitigation_research", {}) or {}

        def run_mitigation():
            if not mit_cfg.get("enabled", False):
                return {"enabled": False, "status": "disabled"}
            if labels is None:
                return {"enabled": True, "status": "pending_data", "reason": "benchmark_labels_required"}
            return OfflineMitigationEvaluator(mit_cfg).run(
                feature_vectors=feature_vectors,
                snapshots=snapshots,
                events=traditional_events,
                risks=traditional_risks,
                labels=np.asarray(labels),
                test_idx=test_idx,
                sna_engine=builder.sna,
                extractor=builder.features,
                anomaly_config=anomaly_config,
                mitigation_config=mitigation_config,
                artifact_manager=self.artifacts,
            )

        out["mitigation"] = self._run_guarded(
            "mitigation_research", run_mitigation,
            enabled=bool(mit_cfg.get("enabled", False)),
            artifact_name="mitigation_research.json", artifact_stage="mitigation",
        )

        twin_cfg = self.config.get("ai_twin", {}) or {}
        out["ai_twin"] = self._run_guarded(
            "ai_twin",
            lambda: TemporalTwinSurrogate(twin_cfg).run(
                feature_df, train_idx, val_idx, test_idx, self.artifacts
            ),
            enabled=bool(twin_cfg.get("enabled", False)),
            artifact_name="twin_surrogate.json", artifact_stage="twin",
        )

        agent_cfg = self.config.get("agentic", {}) or {}

        def run_agentic():
            if not agent_cfg.get("enabled", False):
                return {"enabled": False, "status": "disabled"}
            if labels is None or not traditional_events or not traditional_risks:
                return {
                    "enabled": True,
                    "status": "pending_data",
                    "reason": "benchmark_labels_events_and_risk_records_required",
                }
            return LocalAgenticEvaluator(agent_cfg, self.artifacts).run(
                feature_vectors,
                snapshots,
                traditional_events,
                traditional_risks,
                np.asarray(labels),
                test_idx,
                sna_engine=builder.sna,
                extractor=builder.features,
                anomaly_config=anomaly_config,
                mitigation_config=mitigation_config,
            )

        out["agentic"] = self._run_guarded(
            "agentic", run_agentic,
            enabled=bool(agent_cfg.get("enabled", False)),
            artifact_name="agentic_summary.json", artifact_stage="agentic",
        )

        comparison_cfg = self.config.get("mitigation_comparison", {}) or {}

        def run_comparison():
            if not comparison_cfg.get("enabled", False):
                return {"enabled": False, "status": "disabled"}
            if labels is None or not traditional_events or not traditional_risks:
                return {
                    "enabled": True,
                    "status": "pending_data",
                    "reason": "benchmark_labels_events_and_risk_records_required",
                }
            return MitigationComparisonExperiment(comparison_cfg, self.artifacts).run(
                feature_vectors=feature_vectors,
                snapshots=snapshots,
                events=traditional_events,
                risks=traditional_risks,
                labels=np.asarray(labels),
                test_idx=test_idx,
                sna_engine=builder.sna,
                extractor=builder.features,
                anomaly_config=anomaly_config,
                mitigation_config=mitigation_config,
                agentic_config=agent_cfg,
            )

        out["mitigation_comparison"] = self._run_guarded(
            "mitigation_comparison", run_comparison,
            enabled=bool(comparison_cfg.get("enabled", False)),
            artifact_name="mitigation_comparison.json", artifact_stage="mitigation_comparison",
        )

        gen_cfg = self.config.get("generalization", {}) or {}
        paths = gen_cfg.get("dataset_paths", []) or []
        has_evaluation_inputs = all(gen_cfg.get(k) for k in (
            "source_features_csv", "source_labels_csv", "target_features_csv", "target_labels_csv"
        ))

        def run_generalization():
            if not gen_cfg.get("enabled", False):
                return {"enabled": False, "status": "disabled"}
            return GeneralizationAudit(gen_cfg).run(paths if (paths or has_evaluation_inputs) else [], self.artifacts)

        out["generalization"] = self._run_guarded(
            "generalization", run_generalization,
            enabled=bool(gen_cfg.get("enabled", False)),
            artifact_name="generalization_audit.json", artifact_stage="generalization",
        )

        collective_cfg = self.config.get("collective_controller", {}) or {}

        def run_collective():
            if not collective_cfg.get("enabled", False):
                return {"enabled": False, "status": "disabled"}
            if builder is None or sna_features is None or train_reference_idx is None:
                return {
                    "enabled": True,
                    "status": "pending_data",
                    "reason": "builder_sna_features_and_train_reference_indices_required",
                }
            return CollectiveControllerExperiment(collective_cfg, self.artifacts).run(
                feature_vectors=feature_vectors,
                snapshots=snapshots,
                sna_features=sna_features,
                events=traditional_events,
                risks=traditional_risks,
                labels=labels,
                train_reference_idx=train_reference_idx,
                test_idx=test_idx,
                validation_idx=val_idx,
                annotations=annotations,
                detector_scores=detector_scores or {},
                detector_decisions=detector_decisions or {},
                detector_thresholds=detector_thresholds or {},
                detector_families=detector_families or {},
                detector_status=detector_status or {},
                builder=builder,
                anomaly_config=anomaly_config,
                mitigation_config=mitigation_config,
            )

        out["collective_controller"] = self._run_guarded(
            "collective_controller", run_collective,
            enabled=bool(collective_cfg.get("enabled", False)),
            artifact_name="collective_controller.json", artifact_stage="collective_controller",
        )
        self.artifacts.write_json("remaining_phases.json", out, "phases")
        return out

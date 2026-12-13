"""Machine-readable execution contract for research runs.

Records whether pipeline components were enabled, actually executed, skipped, or
failed, plus expected artifact presence. This is an audit artifact, not a change
to baseline behavior and not a substitute for reviewing model metrics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import json


def _phase_status(configured_enabled: bool, payload: Mapping[str, Any] | None) -> tuple[str, str | None]:
    result = dict(payload or {})
    raw = str(result.get("status", "not_reported")).lower()
    if not configured_enabled:
        return "disabled", result.get("reason") or "disabled_by_configuration"
    if raw in {"complete", "passed", "cross_dataset_evaluation_complete"}:
        return "complete", None
    if raw.startswith("awaiting") or raw in {"pending_data", "awaiting_independent_dataset_and_labels"}:
        return "pending_data", result.get("reason") or raw
    if raw.startswith("failed") or raw in {"error", "schema_error"}:
        return "failed", result.get("reason") or result.get("error") or raw
    if raw in {"ready", "schema_ready_not_evaluated", "schema_ready"}:
        # Schema/protocol validation is readiness only; it does NOT mean
        # cross-dataset metrics were run.
        return "ready_schema_only", "schema validated; cross-dataset performance not evaluated"
    if raw.startswith("skipped") or raw.startswith("disabled_or") or raw == "disabled":
        return "skipped", result.get("reason") or raw
    if raw == "not_reported":
        return "not_reported", "enabled phase returned no explicit status"
    return "incomplete_or_unknown", result.get("reason") or raw


def build_execution_contract(
    *,
    run_dir: str | Path,
    run_id: str,
    config: Mapping[str, Any],
    benchmark_enabled: bool,
    n_windows: int,
    baseline_integrity: Mapping[str, Any],
    model_results: Mapping[str, Any],
    phase_results: Mapping[str, Any],
) -> dict[str, Any]:
    """Return an execution contract with statuses and actual artifact presence."""
    root = Path(run_dir)
    phase_results = dict(phase_results or {})
    model_results = dict(model_results or {})

    core_artifacts = {
        "frozen_baseline_integrity": "integrity/frozen_baseline_integrity.json",
        "environment": "environment.json",
        "model_registry": "available_models.json",
        "features": "representation/features.csv",
        "dataset_stats": "representation/dataset_stats.json",
        "chronological_split": "evaluation/split.json",
        "traditional_baseline_scores": "baseline/traditional_baseline_scores.csv",
        "temporal_protocol_audit": "evaluation/temporal_protocol_audit.json",
        "representation_parity_audit": "evaluation/representation_parity.json",
        "score_orientation_audit": "evaluation/score_orientation_audit.csv",
    }
    if benchmark_enabled:
        core_artifacts.update({
            "model_comparison": "evaluation/model_comparison.csv",
            "temporal_episode_roles": "evaluation/temporal_episode_roles.csv",
            "temporal_episode_interference": "evaluation/temporal_episode_interference.csv",
            "recovery_adjusted_family_metrics": "evaluation/recovery_adjusted_anomaly_type_comparison.csv",
            "recovery_adjusted_overall_metrics": "evaluation/recovery_adjusted_overall_comparison.csv",
            "recovery_aware_operating_rates": "evaluation/recovery_aware_operating_rates.csv",
            "score_orientation_stable_clean": "evaluation/score_orientation_stable_clean.csv",
        })

    artifact_checks = {
        name: {"path": rel, "exists": (root / rel).is_file()}
        for name, rel in core_artifacts.items()
    }

    models: dict[str, Any] = {}
    for name, model_cfg in (config.get("models", {}) or {}).items():
        enabled = bool((model_cfg or {}).get("enabled", True))
        payload = model_results.get(name, {}) if isinstance(model_results.get(name, {}), Mapping) else {}
        score_path = f"models/{str(name).replace('.', '_')}_scores.csv"
        if not enabled:
            status, reason = "disabled", "disabled_by_configuration"
        elif payload.get("status") == "failed":
            status, reason = "failed", str(payload.get("error", "model_failed"))
        elif "fit_audit" in payload:
            status, reason = "complete", None
        else:
            status, reason = "not_reported", "enabled model lacks a complete fit/evaluation record"
        models[str(name)] = {
            "enabled": enabled,
            "status": status,
            "reason": reason,
            "score_artifact": score_path,
            "score_artifact_exists": (root / score_path).is_file(),
            "fit_partition": (payload.get("fit_audit") or {}).get("policy"),
            "standalone_threshold_source": payload.get("threshold_source"),
            "controller_decision_threshold_source": payload.get("controller_decision_threshold_source"),
        }

    phase_specs = {
        "risk_learning": (
            bool((config.get("risk_learning", {}) or {}).get("enabled", False)),
            "risk_learning",
            ["risk_learning/risk_learning.json"],
        ),
        "mitigation_research": (
            bool((config.get("mitigation_research", {}) or {}).get("enabled", False)),
            "mitigation",
            ["mitigation/mitigation_research.json"],
        ),
        "ai_twin": (
            bool((config.get("ai_twin", {}) or {}).get("enabled", False)),
            "ai_twin",
            ["twin/twin_surrogate.json"],
        ),
        "agentic": (
            bool((config.get("agentic", {}) or {}).get("enabled", False)),
            "agentic",
            ["agentic/agentic_summary.json"],
        ),
        "mitigation_comparison": (
            bool((config.get("mitigation_comparison", {}) or {}).get("enabled", False)),
            "mitigation_comparison",
            ["mitigation_comparison/mitigation_comparison.json"],
        ),
        "generalization": (
            bool((config.get("generalization", {}) or {}).get("enabled", False)),
            "generalization",
            ["generalization/generalization_audit.json"],
        ),
        "representation_parity": (
            bool((config.get("representation_parity", {}) or {}).get("enabled", False)),
            "representation_parity",
            ["evaluation/representation_parity.json"],
        ),
        "sna_extensions": (
            bool((config.get("sna_extended", {}) or {}).get("enabled", False)),
            "sna_extensions",
            ["sna/sna_feature_inventory.json", "sna/sna_extended_features.csv"],
        ),
        "collective_controller": (
            bool((config.get("collective_controller", {}) or {}).get("enabled", False)),
            "collective_controller",
            [
                "collective_controller/collective_controller.json",
                "collective_controller/collective_summary.json",
                "collective_controller/collective_states.jsonl",
                "collective_controller/collective_decisions.csv",
            ],
        ),
    }

    phases: dict[str, Any] = {}
    for name, (enabled, result_key, expected_files) in phase_specs.items():
        payload = phase_results.get(result_key, {})
        status, reason = _phase_status(enabled, payload if isinstance(payload, Mapping) else {})
        if name == "generalization" and status == "ready_schema_only":
            reason = "schema/protocol audit only; cross-dataset performance metrics not evaluated"
        if name == "generalization" and status == "pending_data":
            reason = "independent source/target features and labels are required before a transfer result can be claimed"
        if name == "representation_parity" and status == "pending_data":
            reason = str((payload or {}).get("reason", "same-input frozen-baseline reference/candidate tables required"))
        if name == "risk_learning" and enabled and status == "skipped":
            reason = str((payload or {}).get("reason", "independent labels missing or insufficient"))
        checks = {p: (root / p).is_file() for p in expected_files}
        if status == "complete" and not all(checks.values()):
            status = "incomplete_artifacts"
            missing = [p for p, exists in checks.items() if not exists]
            reason = "phase reported complete but required artifacts are missing: " + ", ".join(missing)
        phases[name] = {
            "enabled": enabled,
            "status": status,
            "reason": reason,
            "reported_status": (payload or {}).get("status") if isinstance(payload, Mapping) else None,
            "expected_artifacts": checks,
            "all_expected_artifacts_present": all(checks.values()) if enabled and expected_files else None,
        }

    plan_path = root / "benchmark" / "plan.json"
    plan_meta: dict[str, Any] = {}
    if plan_path.is_file():
        try:
            plan_meta = json.loads(plan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            plan_meta = {}

    missing_core = [name for name, check in artifact_checks.items() if not check["exists"]]
    failed_phases = [name for name, row in phases.items() if row["status"] in {"failed", "incomplete_artifacts"}]
    incomplete_models = [name for name, row in models.items() if row["enabled"] and (row["status"] != "complete" or not row["score_artifact_exists"])]
    enabled_phases_not_complete = [
        name for name, row in phases.items()
        if row["enabled"] and row["status"] != "complete"
    ]
    return {
        "schema_version": "research_execution_contract_v1",
        "run_id": str(run_id),
        "overall_status": "complete" if not missing_core and not failed_phases and not incomplete_models and not enabled_phases_not_complete else "incomplete",
        "benchmark": {
            "enabled": bool(benchmark_enabled),
            "labelled_injection_protocol_expected": bool(benchmark_enabled),
            "n_windows": int(n_windows),
            "target_placement_mode": plan_meta.get("target_placement_mode", "not_run"),
            "target_placement_seeds": plan_meta.get("target_placement_seeds", {}),
            "anomaly_families": plan_meta.get("anomaly_families", []),
            "guard_windows": plan_meta.get("guard_windows"),
        },
        "frozen_baseline": {
            "status": baseline_integrity.get("status"),
            "verified_hashes": baseline_integrity.get("verified_hashes"),
            "expected_hashes": baseline_integrity.get("expected_hashes"),
        },
        "controller_evidence_protocol": {
            "controller_threshold_source_for_learned_models": "clean_training_quantile",
            "validation_labels_used_for_collective_decision_agreement": False,
            "derived_collective_signals_excluded": ["traditional.fusion"],
            "traditional_fusion_retained_as_baseline_comparator": True,
            "collective_enabled": bool((config.get("collective_controller", {}) or {}).get("enabled", False)),
            "sensitivity_enabled": bool(((config.get("collective_controller", {}) or {}).get("decision_sensitivity", {}) or {}).get("enabled", False)),
            "sensitivity_partition": (config.get("collective_controller", {}) or {}).get("sample_partition"),
            "actions_executed": False,
        },
        "core_artifacts": artifact_checks,
        "missing_core_artifacts": missing_core,
        "models": models,
        "enabled_models_not_complete": incomplete_models,
        "enabled_phases_not_complete": enabled_phases_not_complete,
        "phases": phases,
        "failed_enabled_phases": failed_phases,
        "interpretation": "Execution status only; phase completion does not establish scientific validity or model superiority.",
    }

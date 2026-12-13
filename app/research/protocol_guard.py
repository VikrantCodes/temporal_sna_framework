"""Fail-closed validation for collective-policy research protocols.

The guard runs before expensive event replay and distinguishes development-time
sensitivity tuning from one frozen-policy held-out evaluation.
"""
from __future__ import annotations

from typing import Any


def validate_research_config(
    config: dict[str, Any], *, benchmark_mode: str = "auto", max_windows: int | None = None
) -> dict[str, Any]:
    """Validate configuration invariants for policy development/evaluation.

    Returns an audit record or raises ``ValueError`` before a full benchmark is
    started. Test labels are not allowed to participate in sensitivity tuning.
    """
    cc = dict(config.get("collective_controller", {}) or {})
    sensitivity = dict(cc.get("decision_sensitivity", {}) or {})
    frozen_eval = dict(cc.get("fixed_policy_counterfactual_evaluation", {}) or {})
    sensitivity_enabled = bool(sensitivity.get("enabled", False))
    frozen_eval_enabled = bool(frozen_eval.get("enabled", False))
    audit: dict[str, Any] = {
        "status": "not_required" if not (sensitivity_enabled or frozen_eval_enabled) else "pending",
        "decision_sensitivity_enabled": sensitivity_enabled,
        "fixed_policy_counterfactual_evaluation_enabled": frozen_eval_enabled,
        "benchmark_mode": str(benchmark_mode).lower(),
    }
    if not sensitivity_enabled and not frozen_eval_enabled:
        return audit

    errors: list[str] = []
    if sensitivity_enabled and frozen_eval_enabled:
        errors.append("enable either development sensitivity or fixed-policy held-out evaluation, not both")
    if not bool(cc.get("enabled", False)):
        errors.append("collective_controller.enabled must be true")
    if str(benchmark_mode).lower() == "off":
        errors.append("--benchmark off is incompatible with labeled policy evaluation")
    if not bool(config.get("benchmark", {}).get("enabled", False)):
        errors.append("benchmark.enabled must be true for labeled policy evaluation")
    if max_windows is not None:
        errors.append("--max-windows is a plumbing/smoke-test option and cannot be used for labeled policy evaluation")
    if int(cc.get("sample_size", 24)) != 0:
        errors.append("policy evaluation requires sample_size: 0 to evaluate the full labeled partition")
    if bool(cc.get("reasoner", {}).get("enabled", False)):
        errors.append("reasoner.enabled must be false so the measured policy/action is deterministic")
    if not bool(cc.get("counterfactual_verification", False)):
        errors.append("counterfactual_verification must be true for the shared graph-copy counterfactual panel")

    if sensitivity_enabled:
        partition = str(cc.get("sample_partition", "")).strip().lower()
        audit["sample_partition"] = partition
        if partition != "validation":
            errors.append("decision sensitivity must use sample_partition: validation; never tune on test")
        if not bool(sensitivity.get("require_validation_protocol", False)):
            errors.append("decision_sensitivity.require_validation_protocol must be true so the runtime enforces the protocol too")
        action = dict(sensitivity.get("counterfactual_action", {}) or {})
        action_name = str(action.get("action", "")).strip()
        if not action_name or action_name == "NO_ACTION":
            errors.append("decision_sensitivity.counterfactual_action must name a non-NO_ACTION candidate")
        params = action.get("parameters", {})
        if params is not None and not isinstance(params, dict):
            errors.append("decision_sensitivity.counterfactual_action.parameters must be a mapping")
        audit["counterfactual_action"] = action_name or None
        protocol = dict(config.get("benchmark", {}).get("protocol", {}) or {})
        families = protocol.get("anomaly_families", [])
        audit["configured_anomaly_family_count"] = len(families) if isinstance(families, list) else 0
        if isinstance(families, list) and families and len(set(map(str, families))) != len(families):
            errors.append("benchmark.protocol.anomaly_families contains duplicates")
    else:
        partition = str(cc.get("sample_partition", "")).strip().lower()
        audit["sample_partition"] = partition
        if partition != "test":
            errors.append("frozen policy evaluation must use sample_partition: test")
        selection = dict(config.get("selection_metadata", {}) or {})
        policy_id = str(frozen_eval.get("policy_id", selection.get("policy_id", ""))).strip()
        selected_from = str(frozen_eval.get("selected_from_development_summary", selection.get("selected_from_development_summary", ""))).strip()
        if not policy_id:
            errors.append("fixed_policy_counterfactual_evaluation.policy_id is required")
        if not selected_from:
            errors.append("frozen policy must declare selected_from_development_summary provenance")
        action = dict(frozen_eval.get("counterfactual_action", {}) or {})
        action_name = str(action.get("action", "")).strip()
        if not action_name or action_name == "NO_ACTION":
            errors.append("fixed_policy_counterfactual_evaluation.counterfactual_action must name a non-NO_ACTION candidate")
        audit["frozen_policy_id"] = policy_id or None
        audit["counterfactual_action"] = action_name or None
        audit["threshold_selection_on_test"] = False

    if errors:
        audit["status"] = "invalid"
        audit["errors"] = errors
        raise ValueError("Invalid policy research configuration:\n- " + "\n- ".join(errors))
    audit["status"] = "passed"
    audit["errors"] = []
    return audit

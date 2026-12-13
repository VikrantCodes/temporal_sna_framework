#!/usr/bin/env python3
"""Check phase synchronization and artifact contracts for one run or a suite.

This audit is local-only: it reads run artifacts/config only and does not call
LM Studio, the network, or any external service. Scientific warnings (e.g. a
Twin that loses to persistence) are reported separately from wiring failures.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

PHASE_ARTIFACTS = {
    "ai_twin": ["twin/twin_surrogate.json", "twin/twin_test_predictions.csv"],
    "agentic": ["agentic/agentic_summary.json", "agentic/agentic_decisions.csv"],
    "mitigation_research": ["mitigation/mitigation_research.json"],
    "mitigation_comparison": ["mitigation_comparison/mitigation_comparison.json"],
    "risk_learning": ["risk_learning/risk_learning.json"],
    "generalization": ["generalization/generalization_audit.json"],
    "collective_controller": [
        "collective_controller/collective_controller.json",
        "collective_controller/collective_summary.json",
        "collective_controller/collective_states.jsonl",
        "collective_controller/collective_decisions.csv",
    ],
}


def load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value


def run_dirs(root: Path) -> list[Path]:
    if (root / "execution_contract.json").is_file():
        return [root]
    suite = load_json(root / "suite_summary.json")
    if isinstance(suite, dict) and isinstance(suite.get("members"), list):
        dirs = [root / str(item.get("run_id")) for item in suite["members"] if isinstance(item, dict) and item.get("run_id")]
        return [p for p in dirs if p.is_dir()]
    children = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / "execution_contract.json").is_file()] if root.is_dir() else []
    return children or ([root] if (root / "summary.json").is_file() else [])


def _safe_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def audit_run(root: Path) -> dict[str, Any]:
    failures: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}
    contract = load_json(root / "execution_contract.json")
    summary = load_json(root / "summary.json")
    phase_file = load_json(root / "phases" / "remaining_phases.json")
    manifest = load_json(root / "manifest.json")

    if not isinstance(contract, dict):
        failures.append("execution_contract_missing_or_invalid")
        contract = {}
    if not isinstance(summary, dict):
        failures.append("summary_missing_or_invalid")
        summary = {}
    if not isinstance(phase_file, dict):
        failures.append("phases/remaining_phases.json_missing_or_invalid")
        phase_file = {}

    summary_phases = summary.get("remaining_phases", {}) if isinstance(summary.get("remaining_phases", {}), dict) else {}
    # Historical Twin refreshes are post-processing events, not research phases.
    # Older Twin-only rerun scripts wrote these records into remaining_phases.json;
    # comparing them to summary.remaining_phases creates false hard failures.
    is_refresh_marker = lambda name: str(name).startswith("ai_twin_refresh_")
    legacy_refresh_records = {
        str(name): value for name, value in phase_file.items() if is_refresh_marker(name)
    }
    canonical_summary_phases = {
        name: value for name, value in summary_phases.items() if not is_refresh_marker(name)
    }
    canonical_phase_file = {
        name: value for name, value in phase_file.items() if not is_refresh_marker(name)
    }
    mismatched_phases = []
    phase_names = sorted(set(canonical_summary_phases) | set(canonical_phase_file))
    for name in phase_names:
        a, b = canonical_summary_phases.get(name), canonical_phase_file.get(name)
        if a != b:
            mismatched_phases.append(name)
        phase_meta = (contract.get("phases", {}) or {}).get(name, {})
        reported = phase_meta.get("reported_status") if isinstance(phase_meta, dict) else None
        if isinstance(b, dict) and reported is not None and str(reported) != str(b.get("status")):
            mismatched_phases.append(f"{name}:contract_status")
    if mismatched_phases:
        failures.append("phase_status_mismatch:" + ",".join(sorted(set(mismatched_phases))))
    if legacy_refresh_records:
        warnings.append(
            "posthoc_twin_refresh_history_stored_in_phase_map:" + ",".join(sorted(legacy_refresh_records))
        )
    checks["phase_status_synchronization"] = {
        "status": "passed" if not mismatched_phases else "failed",
        "phase_keys_n": len(phase_names),
        "mismatches": sorted(set(mismatched_phases)),
        "ignored_posthoc_refresh_marker_keys": sorted(legacy_refresh_records),
        "note": "ai_twin_refresh_* keys are legacy post-processing history, not canonical phase statuses",
    }
    checks["posthoc_twin_refresh_history"] = legacy_refresh_records

    config = manifest.get("config", {}) if isinstance(manifest, dict) else {}
    if not isinstance(config, dict):
        config = {}

    # Validate every enabled module's contract status and required artifacts.
    phase_checks: dict[str, Any] = {}
    normalized_to_result = {
        "mitigation_research": "mitigation",
        "ai_twin": "ai_twin",
        "agentic": "agentic",
        "mitigation_comparison": "mitigation_comparison",
        "risk_learning": "risk_learning",
        "generalization": "generalization",
        "collective_controller": "collective_controller",
    }
    for phase_name, result_key in normalized_to_result.items():
        cfg_key = "mitigation_research" if phase_name == "mitigation_research" else phase_name
        cfg = config.get(cfg_key, {}) or {}
        enabled = bool(cfg.get("enabled", False)) if isinstance(cfg, dict) else False
        result = phase_file.get(result_key, {}) if isinstance(phase_file, dict) else {}
        result_status = str(result.get("status", "not_reported")) if isinstance(result, dict) else "not_reported"
        contract_phase = (contract.get("phases", {}) or {}).get(phase_name, {}) if isinstance(contract, dict) else {}
        expected = PHASE_ARTIFACTS.get(phase_name, [])
        existing = {rel: (root / rel).is_file() for rel in expected}
        required_for_complete = expected
        # Artifact-presence gates are stricter only when that branch reports complete.
        missing_complete = [rel for rel in required_for_complete if not existing[rel]] if result_status == "complete" else []
        if missing_complete:
            failures.append(f"{phase_name}:complete_but_missing_artifacts:{','.join(missing_complete)}")
        reported_enabled = bool(contract_phase.get("enabled", enabled)) if isinstance(contract_phase, dict) else enabled
        if enabled != reported_enabled:
            failures.append(f"{phase_name}:config_contract_enabled_mismatch")
        if enabled and result_status in {"not_reported", "disabled"}:
            failures.append(f"{phase_name}:enabled_but_not_executed")
        if enabled and result_status in {"pending_data", "skipped", "incomplete_or_unknown"}:
            warnings.append(f"{phase_name}:enabled_but_not_complete:{result_status}")
        if result_status == "failed":
            failures.append(f"{phase_name}:reported_failed:{result.get('error', result.get('reason', 'see phase artifact'))}")
        phase_checks[phase_name] = {
            "configured_enabled": enabled,
            "reported_status": result_status,
            "contract_status": contract_phase.get("status") if isinstance(contract_phase, dict) else None,
            "artifacts": existing,
            "reason": result.get("reason") if isinstance(result, dict) else "phase result not a mapping",
        }
    checks["research_phases"] = phase_checks

    models = (contract.get("models", {}) or {}) if isinstance(contract, dict) else {}
    incomplete_models = []
    for name, model in models.items():
        if not isinstance(model, dict) or not model.get("enabled"):
            continue
        path = model.get("score_artifact")
        exists = bool(path and (root / str(path)).is_file())
        if model.get("status") != "complete" or not exists:
            incomplete_models.append(str(name))
    checks["learned_models"] = {
        "configured_n": len(models),
        "enabled_n": sum(1 for m in models.values() if isinstance(m, dict) and m.get("enabled")),
        "incomplete": incomplete_models,
    }
    if incomplete_models:
        failures.append("enabled_model_paths_incomplete:" + ",".join(incomplete_models))

    # Twin scientific sanity must evaluate the selected hybrid forecast, not the
    # backward-compatible raw MLP candidate fields at the top level.
    twin = phase_file.get("ai_twin", {}) if isinstance(phase_file, dict) else {}
    if isinstance(twin, dict) and twin.get("status") == "complete":
        selected = twin.get("selected_forecast", {})
        selected = selected if isinstance(selected, dict) else {}
        baseline = twin.get("persistence_baseline", {})
        baseline = baseline if isinstance(baseline, dict) else {}
        selected_test = selected.get("test", {})
        selected_test = selected_test if isinstance(selected_test, dict) else {}
        baseline_test = baseline.get("test", {}) if isinstance(baseline.get("test", {}), dict) else {}
        model_rmse = _safe_float(selected_test.get("rmse"))
        base_rmse = _safe_float(baseline_test.get("rmse"))
        skill = _safe_float(selected.get("test_rmse_skill_vs_persistence"))
        skill_source = "selected_forecast"
        if skill is None:
            # Backward compatibility for pre-hybrid Twin outputs.
            skill = _safe_float(twin.get("test_rmse_skill_vs_persistence"))
            skill_source = "raw_candidate_legacy_fallback"
            model_rmse = model_rmse if model_rmse is not None else _safe_float((twin.get("test") or {}).get("rmse"))
        raw_skill = _safe_float(twin.get("test_rmse_skill_vs_persistence"))
        if model_rmse is None or base_rmse is None:
            warnings.append("ai_twin:heldout_rmse_not_finite")
        if skill is not None and skill <= 0:
            warnings.append("ai_twin:selected_forecast_does_not_beat_persistence_on_test")
        elif skill is not None and skill < 0.02:
            warnings.append("ai_twin:selected_forecast_gain_below_2pct_review_margin")
        checks["ai_twin_baseline_comparison"] = {
            "selected_forecast_test_rmse": model_rmse,
            "persistence_test_rmse": base_rmse,
            "selected_forecast_test_rmse_skill_vs_persistence": skill,
            "raw_mlp_candidate_test_rmse_skill_vs_persistence": raw_skill,
            "skill_metric_source": skill_source,
            "better_than_persistence": bool(skill is not None and skill > 0),
            "gain_at_least_2pct": bool(skill is not None and skill >= 0.02),
            "test_evaluation_status": twin.get("test_evaluation_status"),
            "interpretation": "selected next-window feature-state forecast only; not a topology-generating digital twin; test metrics are diagnostic if the test period was previously inspected",
        }

    # Agentic model-call health is separate from phase/artifact completion.
    agent_result = phase_file.get("agentic", {}) if isinstance(phase_file, dict) else {}
    if isinstance(agent_result, dict) and agent_result.get("status") == "complete":
        llm_rate = _safe_float(agent_result.get("lm_success_rate"))
        fallback_rate = _safe_float(agent_result.get("fallback_rate"))
        grounding_rate = _safe_float(agent_result.get("target_grounding_rate_requested"))
        if llm_rate is not None and llm_rate < 0.95:
            warnings.append("agentic:local_llm_success_rate_below_0.95")
        if fallback_rate is not None and fallback_rate > 0.05:
            warnings.append("agentic:fallback_rate_above_0.05")
        if grounding_rate is not None and grounding_rate < 0.80:
            warnings.append("agentic:requested_target_grounding_below_0.80")
        checks["agentic_runtime_quality"] = {
            "lm_success_rate": llm_rate,
            "fallback_rate": fallback_rate,
            "target_grounding_rate_requested": grounding_rate,
            "thresholds_are_diagnostic_not_policy_selection": True,
        }

    # Local model config validation only; no request is sent from this audit.
    agent_cfg = config.get("agentic", {}) or {}
    lm_cfg = agent_cfg.get("lm_studio", {}) if isinstance(agent_cfg, dict) else {}
    base_url = str(lm_cfg.get("base_url", ""))
    model_id = str(lm_cfg.get("model", ""))
    local_ok = base_url.startswith("http://127.0.0.1:") or base_url.startswith("http://localhost:") or base_url.startswith("http://[::1]:")
    if bool(agent_cfg.get("enabled", False)) and (not agent_cfg.get("local_only", False) or not local_ok):
        failures.append("agentic:local_only_endpoint_contract_failed")
    checks["local_lm_studio_config"] = {
        "enabled": bool(agent_cfg.get("enabled", False)),
        "local_only": bool(agent_cfg.get("local_only", False)),
        "base_url": base_url,
        "loopback_endpoint": local_ok,
        "configured_model": model_id,
        "availability_checked": False,
        "note": "Run verify_local_lm_studio.py on the project Mac to check live local availability.",
    }
    if bool(agent_cfg.get("enabled", False)) and not model_id:
        failures.append("agentic:local_model_id_missing")

    # Do not conflate the CollectiveState gate with an action that was executed.
    collective_result = phase_file.get("collective_controller", {}) if isinstance(phase_file, dict) else {}
    if isinstance(collective_result, dict):
        checks["collective_action_semantics"] = {
            "status": collective_result.get("status"),
            "actions_executed": False,
            "interpretation": "offline decision/counterfactual only; no live graph intervention",
        }

    contract_baseline = (contract.get("frozen_baseline", {}) or {}) if isinstance(contract, dict) else {}
    checks["frozen_baseline"] = {
        "status": contract_baseline.get("status"),
        "verified_hashes": contract_baseline.get("verified_hashes"),
        "expected_hashes": contract_baseline.get("expected_hashes"),
    }
    if contract_baseline.get("status") != "passed" or contract_baseline.get("verified_hashes") != contract_baseline.get("expected_hashes"):
        failures.append("frozen_baseline_integrity_not_passed")

    status = "failed_integration_checks" if failures else ("integration_checks_passed_with_pending_work" if warnings else "integration_checks_passed_scientific_review_still_required")
    return {
        "schema_version": "research_integration_audit_v1",
        "run_dir": str(root),
        "status": status,
        "checks": checks,
        "failures": failures,
        "warnings": warnings,
        "scientific_claim_guard": "module/artifact synchronization is not scientific validity or a model-selection result",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="a run directory or a suite directory")
    parser.add_argument("--output", type=Path, default=None, help="optional output JSON path")
    args = parser.parse_args()
    root = args.path.resolve()
    dirs = run_dirs(root)
    if not dirs:
        print(json.dumps({"status": "failed_integration_checks", "error": "no run directories found", "path": str(root)}, indent=2))
        return 2
    reports = [audit_run(p) for p in dirs]
    suite = {
        "schema_version": "research_integration_audit_suite_v1",
        "path": str(root),
        "runs_n": len(reports),
        "status": "failed_integration_checks" if any(r["failures"] for r in reports) else (
            "integration_checks_passed_with_pending_work" if any(r["warnings"] for r in reports) else "integration_checks_passed_scientific_review_still_required"
        ),
        "runs": reports,
    }
    rendered = json.dumps(suite, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 1 if suite["status"] == "failed_integration_checks" else 0


if __name__ == "__main__":
    raise SystemExit(main())

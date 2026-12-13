"""Integrated, read-only report for a research run or multi-seed suite.

The report separates computational execution, missing-input blockers, model
quality diagnostics, and scientific claims. It never selects a policy or
changes model outputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    except (OSError, UnicodeError, csv.Error):
        return []


def _run_dirs(root: Path, suite: dict[str, Any] | None) -> list[tuple[str, Path, Any]]:
    members: list[tuple[str, Path, Any]] = []
    if isinstance(suite, dict) and isinstance(suite.get("members"), list):
        for member in suite["members"]:
            if not isinstance(member, dict):
                continue
            run_id = str(member.get("run_id", "")).strip()
            if run_id:
                members.append((run_id, root / run_id, member))
    if members:
        return members
    if (root / "execution_contract.json").is_file():
        return [(root.name, root, {})]
    for child in sorted(root.glob("seed_*")):
        if child.is_dir() and (child / "execution_contract.json").is_file():
            members.append((child.name, child, {}))
    return members


def _phase_rows(run_dir: Path, contract: dict[str, Any]) -> list[dict[str, Any]]:
    reported = _json(run_dir / "phases" / "remaining_phases.json")
    summary = _json(run_dir / "summary.json")
    summary_phases = summary.get("remaining_phases", {}) if isinstance(summary, dict) else {}
    reported_phases = reported if isinstance(reported, dict) else {}
    contract_phases = contract.get("phases", {}) if isinstance(contract.get("phases", {}), dict) else {}
    # Post-hoc Twin refresh records are provenance events, not execution phases.
    is_refresh_marker = lambda name: str(name).startswith("ai_twin_refresh_")
    names = sorted(
        name for name in (set(summary_phases) | set(reported_phases) | set(contract_phases))
        if not is_refresh_marker(name)
    )
    rows: list[dict[str, Any]] = []
    for name in names:
        contract_item = contract_phases.get(name, {}) if isinstance(contract_phases.get(name, {}), dict) else {}
        report_item = reported_phases.get(name, {}) if isinstance(reported_phases.get(name, {}), dict) else {}
        summary_item = summary_phases.get(name, {}) if isinstance(summary_phases.get(name, {}), dict) else {}
        enabled = bool(contract_item.get("enabled", report_item.get("enabled", summary_item.get("enabled", False))))
        status = str(report_item.get("status", summary_item.get("status", contract_item.get("status", "not_reported"))))
        reason = report_item.get("reason") or summary_item.get("reason") or contract_item.get("reason")
        rows.append({
            "phase": str(name),
            "enabled": enabled,
            "status": status,
            "reason": str(reason) if reason else None,
            "artifacts_present": report_item.get("all_expected_artifacts_present", contract_item.get("all_expected_artifacts_present")),
            "contract_status": contract_item.get("status"),
        })
    return rows


def _twin_report(run_dir: Path) -> dict[str, Any] | None:
    report = _json(run_dir / "twin" / "twin_surrogate.json")
    if not isinstance(report, dict):
        return None
    selected = report.get("selected_forecast", {})
    selected = selected if isinstance(selected, dict) else {}
    cv = report.get("selection_cv", {})
    cv = cv if isinstance(cv, dict) else {}
    candidates = cv.get("candidate_models", {})
    candidates = candidates if isinstance(candidates, dict) else {}
    route_counts = selected.get("selected_forecaster_counts", {})
    route_counts = route_counts if isinstance(route_counts, dict) else {}
    folds = cv.get("folds", [])
    baseline = report.get("persistence_baseline", {})
    baseline = baseline if isinstance(baseline, dict) else {}
    baseline_validation = baseline.get("validation", {}) if isinstance(baseline.get("validation", {}), dict) else {}
    baseline_test = baseline.get("test", {}) if isinstance(baseline.get("test", {}), dict) else {}
    selected_validation = selected.get("validation", {}) if isinstance(selected.get("validation", {}), dict) else {}
    selected_test = selected.get("test", {}) if isinstance(selected.get("test", {}), dict) else {}
    val_skill = _finite(selected.get("validation_rmse_skill_vs_persistence"))
    if val_skill is None:
        val_rmse, base_rmse = _finite(selected_validation.get("rmse")), _finite(baseline_validation.get("rmse"))
        if val_rmse is not None and base_rmse is not None and base_rmse > 0:
            val_skill = 1.0 - val_rmse / base_rmse
    test_skill = _finite(selected.get("test_rmse_skill_vs_persistence"))
    if test_skill is None:
        test_rmse, base_rmse = _finite(selected_test.get("rmse")), _finite(baseline_test.get("rmse"))
        if test_rmse is not None and base_rmse is not None and base_rmse > 0:
            test_skill = 1.0 - test_rmse / base_rmse
    routes = selected.get("feature_routes", [])
    routes = routes if isinstance(routes, list) else []
    selected_routes = [
        {
            "feature": route.get("feature"),
            "selected_forecaster": route.get("selected_forecaster"),
            "selection_reason": route.get("selection_reason"),
            "selected_cv_skill": _finite(route.get("selected_selection_skill_vs_persistence")),
            "cv_qualification_by_model": route.get("candidate_cv_qualification_by_model", {}),
        }
        for route in routes if isinstance(route, dict)
    ]
    return {
        "status": report.get("status"),
        "quality_status": report.get("quality_status"),
        "model": report.get("model"),
        "target_feature_count": len(report.get("target_features", [])) if isinstance(report.get("target_features"), list) else None,
        "train_sequences": report.get("train_sequences"),
        "selection_cv_status": cv.get("status"),
        "selection_cv_method": cv.get("method"),
        "selection_cv_folds_completed": cv.get("completed_folds", len(folds) if isinstance(folds, list) else None),
        "selection_used_validation": cv.get("selection_used_validation_partition"),
        "selection_used_test": cv.get("selection_used_test_partition"),
        # This is an all-target, pooled RMSE skill, not the arithmetic mean of per-feature skills.
        "selected_pooled_validation_rmse_skill": val_skill,
        "selected_pooled_test_rmse_skill": test_skill,
        # Backward-compatible raw MLP fields are preserved by the Twin report.
        "raw_mlp_test_rmse_skill": _finite((report.get("candidate_model") or {}).get("test_rmse_skill_vs_persistence", report.get("test_rmse_skill_vs_persistence"))),
        "persistence_test_rmse": _finite((report.get("persistence_baseline") or {}).get("test", {}).get("rmse")),
        "selected_forecaster_counts": {str(k): int(v) for k, v in route_counts.items() if isinstance(v, (int, float))},
        "selected_feature_names": [r["feature"] for r in selected_routes if r.get("feature") and r.get("selected_forecaster") != "persistence"],
        "feature_routes": selected_routes,
        "selected_candidate_feature_count": selected.get("selected_candidate_feature_count"),
        "persistence_fallback_feature_count": selected.get("persistence_fallback_feature_count"),
        "test_partition_used_for_fit_or_model_selection": report.get("test_partition_used_for_fit_or_model_selection", selected.get("test_partition_used_for_fit_or_model_selection")),
        "test_evaluation_status": report.get("test_evaluation_status"),
        "interpretation": report.get("interpretation"),
        "candidate_cv_oof_skill_by_model": {
            str(name): _finite(item.get("out_of_fold_rmse_skill_vs_persistence"))
            for name, item in candidates.items() if isinstance(item, dict)
        },
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _posthoc_refresh_history(
    summary: dict[str, Any], manifest: dict[str, Any] | None, phase_report: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Collect Twin refresh provenance without misclassifying it as a phase."""
    records: list[dict[str, Any]] = []
    for source in (
        summary.get("posthoc_twin_refreshes", []),
        (manifest or {}).get("posthoc_twin_refreshes", []),
    ):
        if isinstance(source, list):
            records.extend(item for item in source if isinstance(item, dict))
    if isinstance(phase_report, dict):
        records.extend(
            value for key, value in phase_report.items()
            if str(key).startswith("ai_twin_refresh_") and isinstance(value, dict)
        )
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        token = json.dumps(record, sort_keys=True, default=str, separators=(",", ":"))
        if token not in seen:
            seen.add(token)
            result.append(record)
    result.sort(key=lambda item: str(item.get("refreshed_at_utc", "")))
    return result


def _safe_run_artifact_path(run_dir: Path, raw_path: Any) -> Path | None:
    if not raw_path:
        return None
    candidate = Path(str(raw_path)).expanduser()
    candidate = candidate if candidate.is_absolute() else run_dir / candidate
    try:
        resolved = candidate.resolve()
        resolved.relative_to(run_dir.resolve())
    except (OSError, ValueError):
        return None
    return resolved if resolved.is_file() else None


def _twin_feature_input_path(run_dir: Path, refresh_history: list[dict[str, Any]]) -> Path | None:
    # Use the exact source recorded by the latest refresh; the rerun utility
    # selects representation/features.csv before core_features.csv.
    for record in reversed(refresh_history):
        found = _safe_run_artifact_path(run_dir, record.get("source_features"))
        if found is not None:
            return found
    for relative in ("representation/features.csv", "representation/core_features.csv"):
        found = _safe_run_artifact_path(run_dir, relative)
        if found is not None:
            return found
    return None


def _twin_training_input_fingerprint(
    run_dir: Path, feature_path: Path | None, twin_report: dict[str, Any] | None
) -> dict[str, Any]:
    """Hash the exact target columns and train indices used by Twin CV."""
    split_path = run_dir / "evaluation" / "split.json"
    split = _json(split_path)
    report = twin_report if isinstance(twin_report, dict) else {}
    target_features = report.get("target_features", [])
    if not isinstance(target_features, list):
        target_features = []
    if feature_path is None or not isinstance(split, dict) or not isinstance(split.get("train"), list) or not target_features:
        return {"status": "unavailable", "reason": "Twin feature source, train split, or target columns missing"}
    try:
        train_indices = [int(value) for value in split["train"]]
        wanted = set(train_indices)
        with feature_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            missing = [name for name in target_features if name not in fieldnames]
            if missing:
                return {"status": "unavailable", "reason": "target columns missing: " + ",".join(missing)}
            hasher = hashlib.sha256()
            hasher.update(json.dumps({"train_indices": train_indices, "target_features": target_features}, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            count = 0
            for row_index, row in enumerate(reader):
                if row_index in wanted:
                    hasher.update(json.dumps([row.get(name, "") for name in target_features], separators=(",", ":")).encode("utf-8"))
                    hasher.update(b"\n")
                    count += 1
            if count != len(train_indices):
                return {"status": "unavailable", "reason": f"hashed {count} of {len(train_indices)} training rows"}
            return {
                "status": "complete",
                "source_feature_path": str(feature_path.relative_to(run_dir)),
                "source_feature_sha256": _sha256_file(feature_path),
                "split_sha256": _sha256_file(split_path),
                "train_index_count": len(train_indices),
                "target_feature_count": len(target_features),
                "training_target_matrix_sha256": hasher.hexdigest(),
            }
    except (OSError, UnicodeError, csv.Error, TypeError, ValueError) as exc:
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}


def _audit_existing(run_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    try:
        from audit_research_completion import audit_run as completion_audit
        result["completion_audit"] = completion_audit(run_dir)
    except Exception as exc:  # report must still be available if a legacy audit fails
        result["completion_audit_error"] = f"{type(exc).__name__}: {exc}"
    try:
        from audit_research_integration import audit_run as integration_audit
        result["integration_audit"] = integration_audit(run_dir)
    except Exception as exc:
        result["integration_audit_error"] = f"{type(exc).__name__}: {exc}"
    return result


def build_report(path: str | Path) -> dict[str, Any]:
    root = Path(path).resolve()
    suite_summary = _json(root / "suite_summary.json")
    suite = suite_summary if isinstance(suite_summary, dict) else None
    members = _run_dirs(root, suite)
    if not members:
        raise FileNotFoundError(f"No research run directories found under {root}")

    run_rows: list[dict[str, Any]] = []
    all_phases: list[dict[str, Any]] = []
    all_models: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    audit_warnings: list[dict[str, str]] = []
    hard_failures: list[str] = []
    pending_inputs: list[dict[str, str]] = []
    twin_rows: list[dict[str, Any]] = []
    posthoc_refresh_rows: list[dict[str, Any]] = []

    for member_name, run_dir, member_meta in members:
        contract = _json(run_dir / "execution_contract.json")
        summary = _json(run_dir / "summary.json")
        contract = contract if isinstance(contract, dict) else {}
        summary = summary if isinstance(summary, dict) else {}
        phases = _phase_rows(run_dir, contract)
        models = contract.get("models", {}) if isinstance(contract.get("models", {}), dict) else {}
        enabled_models = [
            {"model": str(name), "enabled": True, "status": str(item.get("status", "not_reported")),
             "score_artifact_exists": bool(item.get("score_artifact_exists", False)),
             "reason": item.get("reason")}
            for name, item in models.items()
            if isinstance(item, dict) and item.get("enabled")
        ]
        incomplete_models = [m["model"] for m in enabled_models if m["status"] != "complete" or not m["score_artifact_exists"]]
        failed_phases = [p for p in phases if p["enabled"] and p["status"] in {"failed", "error"}]
        pending_phases = [p for p in phases if p["enabled"] and p["status"] in {"pending_data", "awaiting_independent_dataset_and_labels", "awaiting_clean_candidate_run", "skipped", "skipped_missing_inputs", "incomplete_or_unknown"}]
        baseline = contract.get("frozen_baseline", {}) if isinstance(contract.get("frozen_baseline", {}), dict) else {}
        if not baseline:
            baseline = member_meta.get("frozen_baseline_integrity", {}) if isinstance(member_meta, dict) else {}
        baseline_ok = baseline.get("status") == "passed" and not baseline.get("mismatches", [])
        # Existing audit scripts detect phase/config/artifact wiring issues. Keep warnings separate from missing scientific inputs.
        audit = _audit_existing(run_dir)
        completion = audit.get("completion_audit", {})
        integration = audit.get("integration_audit", {})
        audit_failures = list(completion.get("failures", []) if isinstance(completion, dict) else [])
        audit_failures += list(integration.get("failures", []) if isinstance(integration, dict) else [])
        if isinstance(integration, dict):
            audit_warnings.extend(
                {"run_id": member_name, "warning": str(warning)}
                for warning in integration.get("warnings", [])
            )
        if isinstance(completion, dict):
            for pending in completion.get("pending_phases", []) or []:
                if isinstance(pending, dict):
                    audit_warnings.append({
                        "run_id": member_name,
                        "warning": f"pending_phase:{pending.get('phase')}:{pending.get('status')}:{pending.get('reason') or ''}".strip(":"),
                    })
        # Older suite auditors treat pending-data phases as non-success; classify these as blockers, not runtime crashes.
        only_pending_contract = bool(pending_phases) and not failed_phases and not incomplete_models and baseline_ok
        hard_member_failures = []
        if not (run_dir / "summary.json").is_file():
            hard_member_failures.append("summary_missing")
        if not (run_dir / "execution_contract.json").is_file():
            hard_member_failures.append("execution_contract_missing")
        if not baseline_ok:
            hard_member_failures.append("frozen_baseline_integrity_not_passed")
        if incomplete_models:
            hard_member_failures.append("enabled_models_incomplete:" + ",".join(incomplete_models))
        if failed_phases:
            hard_member_failures.append("enabled_phases_failed:" + ",".join(p["phase"] for p in failed_phases))
        # Preserve audit-detected integration failures except for the known aggregate suite counter issue caused by pending inputs.
        for failure in audit_failures:
            if str(failure).startswith("suite_did_not_complete_all_requested_seeds") and only_pending_contract:
                continue
            if str(failure).startswith("suite_member_count_does_not_match_requested_seeds"):
                continue
            if failure not in hard_member_failures:
                hard_member_failures.append(str(failure))
        hard_failures.extend(f"{member_name}:{item}" for item in hard_member_failures)
        for phase in pending_phases:
            blocker = {"run_id": member_name, "phase": phase["phase"], "status": phase["status"], "reason": phase.get("reason") or "required input or evaluation is not available"}
            pending_inputs.append(blocker)
        manifest_doc = _json(run_dir / "manifest.json")
        manifest_doc = manifest_doc if isinstance(manifest_doc, dict) else {}
        phase_doc = _json(run_dir / "phases" / "remaining_phases.json")
        phase_doc = phase_doc if isinstance(phase_doc, dict) else {}
        refresh_history = _posthoc_refresh_history(summary, manifest_doc, phase_doc)
        posthoc_refresh_rows.extend({"run_id": member_name, **record} for record in refresh_history)
        feature_path = _twin_feature_input_path(run_dir, refresh_history)
        feature_table_sha256 = _sha256_file(feature_path) if feature_path is not None else None
        feature_table_rows = None
        feature_table_columns = None
        if feature_path is not None:
            try:
                with feature_path.open("r", newline="", encoding="utf-8") as feature_handle:
                    reader = csv.reader(feature_handle)
                    header = next(reader, [])
                    feature_table_columns = len(header)
                    feature_table_rows = sum(1 for _ in reader)
            except (OSError, UnicodeError, csv.Error):
                pass
        run_row = {
            "run_id": member_name,
            "seed": member_meta.get("seed") if isinstance(member_meta, dict) else None,
            "runner_status": member_meta.get("status") if isinstance(member_meta, dict) else summary.get("status"),
            "windows": summary.get("n_windows", member_meta.get("n_windows") if isinstance(member_meta, dict) else None),
            "baseline_integrity": "passed" if baseline_ok else "failed_or_missing",
            "enabled_models_n": len(enabled_models),
            "enabled_models_complete_n": sum(m["status"] == "complete" and m["score_artifact_exists"] for m in enabled_models),
            "incomplete_models": incomplete_models,
            "enabled_phases_n": sum(p["enabled"] for p in phases),
            "enabled_phases_complete_n": sum(p["enabled"] and p["status"] == "complete" for p in phases),
            "enabled_phases_pending_input_n": len(pending_phases),
            "enabled_phases_failed_n": len(failed_phases),
            "contract_status": contract.get("overall_status"),
            "decision_sensitivity_status": (member_meta.get("decision_sensitivity", {}) or {}).get("status") if isinstance(member_meta, dict) else None,
            "decision_sensitivity_partition": (member_meta.get("decision_sensitivity", {}) or {}).get("sample_partition") if isinstance(member_meta, dict) else None,
            "decision_sensitivity_policy_variants": (member_meta.get("decision_sensitivity", {}) or {}).get("policy_variant_count") if isinstance(member_meta, dict) else None,
            "fixed_policy_counterfactual_status": (member_meta.get("fixed_policy_counterfactual_evaluation", {}) or {}).get("status") if isinstance(member_meta, dict) else None,
            "feature_table_path": str(feature_path.relative_to(run_dir)) if feature_path is not None else None,
            "feature_table_sha256": feature_table_sha256,
            "feature_table_rows": feature_table_rows,
            "feature_table_columns": feature_table_columns,
            "posthoc_twin_refresh_count": len(refresh_history),
            "latest_posthoc_twin_refresh": refresh_history[-1] if refresh_history else None,
            "integration_audit_status": integration.get("status") if isinstance(integration, dict) else None,
            "completion_audit_status": completion.get("status") if isinstance(completion, dict) else None,
            "hard_failures": hard_member_failures,
        }
        twin_json = _json(run_dir / "twin" / "twin_surrogate.json")
        twin_json = twin_json if isinstance(twin_json, dict) else None
        twin = _twin_report(run_dir)
        fingerprint = _twin_training_input_fingerprint(run_dir, feature_path, twin_json)
        run_row["twin_training_input_fingerprint"] = fingerprint
        run_row["twin_training_target_matrix_sha256"] = fingerprint.get("training_target_matrix_sha256")
        if twin is not None:
            twin_rows.append({"run_id": member_name, "seed": run_row["seed"], **twin, "training_input_fingerprint": fingerprint})
            run_row["twin_status"] = twin.get("status")
            run_row["twin_selected_pooled_test_skill"] = twin.get("selected_pooled_test_rmse_skill")
            run_row["twin_selected_pooled_validation_skill"] = twin.get("selected_pooled_validation_rmse_skill")
        else:
            run_row["twin_status"] = "not_present_or_disabled"
        run_rows.append(run_row)
        all_phases.extend({"run_id": member_name, **p} for p in phases)
        all_models.extend({"run_id": member_name, **m} for m in enabled_models)
        audits.append({"run_id": member_name, **audit})

    pending_any = bool(pending_inputs)
    if hard_failures:
        execution_state = "failed_checks"
        research_state = "blocked_by_execution_failures"
    elif pending_any:
        execution_state = "core_outputs_written_with_no_hard_integrity_failures"
        research_state = "incomplete_pending_required_inputs_or_phases"
    else:
        execution_state = "execution_and_enabled_phases_complete"
        research_state = "ready_for_scientific_review_not_automatically_validated"

    selected_skills = [r["selected_pooled_test_rmse_skill"] for r in twin_rows if r.get("selected_pooled_test_rmse_skill") is not None]
    selected_val_skills = [r["selected_pooled_validation_rmse_skill"] for r in twin_rows if r.get("selected_pooled_validation_rmse_skill") is not None]
    feature_hashes = [r.get("feature_table_sha256") for r in run_rows if r.get("feature_table_sha256")]
    training_matrix_hashes = [r.get("twin_training_target_matrix_sha256") for r in run_rows if r.get("twin_training_target_matrix_sha256")]
    feature_sets = [set(r.get("selected_feature_names", [])) for r in twin_rows]
    selected_feature_counts: Counter[str] = Counter()
    for feature_set in feature_sets:
        selected_feature_counts.update(feature_set)
    common_selected_features = sorted(set.intersection(*feature_sets)) if feature_sets else []
    all_selected_features = sorted(set.union(*feature_sets)) if feature_sets else []
    cv_score_by_model: dict[str, list[float]] = {}
    for twin in twin_rows:
        for name, score in (twin.get("candidate_cv_oof_skill_by_model", {}) or {}).items():
            if score is not None:
                cv_score_by_model.setdefault(name, []).append(float(score))
    cv_score_invariance = {
        name: {
            "scores_by_run": values,
            "identical_across_runs": bool(values) and all(math.isclose(values[0], value, rel_tol=0.0, abs_tol=1e-12) for value in values[1:]),
            "scope": "pooled_all_target_features_training_only_rolling_origin_oof_skill",
        }
        for name, values in cv_score_by_model.items()
    }
    model_test_metrics = _csv_rows(root / "test_metrics_mean_std.csv")
    mitigation_comparison_metrics = _csv_rows(root / "mitigation_comparison_all_seeds.csv")
    report = {
        "schema_version": "integrated_research_report_v2",
        "artifact_root": str(root),
        "suite_id": suite.get("suite_id", root.name) if suite else root.name,
        "run_type": "multi_seed_suite" if suite else "single_run_or_seed_directory",
        "created_from_existing_artifacts_only": True,
        "execution_state": execution_state,
        "research_state": research_state,
        "scientific_claims": "not automatically validated; report distinguishes artifact execution from scientific evidence",
        "summary": {
            "runs_found_n": len(run_rows),
            "runs_with_core_artifacts_and_baseline_pass_n": sum(r["baseline_integrity"] == "passed" and not r["incomplete_models"] for r in run_rows),
            "models_enabled_n_total": sum(r["enabled_models_n"] for r in run_rows),
            "models_complete_n_total": sum(r["enabled_models_complete_n"] for r in run_rows),
            "phases_pending_required_inputs_n_total": len(pending_inputs),
            "hard_failures_n": len(hard_failures),
            # Skills here are means of run-level pooled-output RMSE skill. They are not means of per-feature skill.
            "twin_mean_of_per_run_selected_pooled_test_rmse_skill": mean(selected_skills) if selected_skills else None,
            "twin_min_of_per_run_selected_pooled_test_rmse_skill": min(selected_skills) if selected_skills else None,
            "twin_max_of_per_run_selected_pooled_test_rmse_skill": max(selected_skills) if selected_skills else None,
            "twin_mean_of_per_run_selected_pooled_validation_rmse_skill": mean(selected_val_skills) if selected_val_skills else None,
            "twin_test_skill_interpretation": "diagnostic_only_if_the_test_period_was_previously_inspected; positive means lower pooled RMSE than persistence",
            "feature_table_unique_hashes_n": len(set(feature_hashes)),
            "feature_tables_found_n": len(feature_hashes),
            "twin_training_target_matrix_unique_hashes_n": len(set(training_matrix_hashes)),
            "twin_training_target_matrices_found_n": len(training_matrix_hashes),
            "twin_training_target_matrices_identical_across_runs": bool(training_matrix_hashes) and len(set(training_matrix_hashes)) == 1,
            "selected_twin_features_common_to_all_runs": common_selected_features,
            "selected_twin_feature_union": all_selected_features,
            "pooled_cv_score_invariance_by_model": cv_score_invariance,
        },
        "run_rows": run_rows,
        "enabled_models": all_models,
        "model_test_metrics_from_test_metrics_mean_std_csv": model_test_metrics,
        "mitigation_comparison_aggregate_rows": mitigation_comparison_metrics,
        "phases": all_phases,
        "pending_inputs_or_phases": pending_inputs,
        "audit_warnings": audit_warnings,
        "hard_failures": hard_failures,
        "twin_by_run": twin_rows,
        "posthoc_twin_refresh_history": posthoc_refresh_rows,
        "twin_feature_selection_stability": {
            "selected_feature_counts_across_runs": dict(sorted(selected_feature_counts.items())),
            "selected_in_all_runs": common_selected_features,
            "selected_in_any_run": all_selected_features,
        },
        "audits": audits,
        "suite_summary_legacy_n_success": suite.get("n_success") if suite else None,
        "suite_summary_legacy_n_requested": suite.get("n_requested") if suite else None,
        "suite_success_counter_note": "The legacy n_success counts members whose overall status is complete. Pending-data phases can make it zero even when core models and baseline checks succeeded; inspect the separate counts in this report.",
    }
    return report


def _md(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# Research Suite Report: {report['suite_id']}",
        "",
        f"- **Execution state:** `{report['execution_state']}`",
        f"- **Research readiness:** `{report['research_state']}`",
        f"- **Scientific validity:** `{report['scientific_claims']}`",
        f"- **Artifact root:** `{report['artifact_root']}`",
        "",
        "## At a glance",
        "",
        f"- Run directories found: **{s['runs_found_n']}**",
        f"- Runs with baseline integrity passed and no incomplete enabled models: **{s['runs_with_core_artifacts_and_baseline_pass_n']}**",
        f"- Enabled learned models complete: **{s['models_complete_n_total']} / {s['models_enabled_n_total']}**",
        f"- Enabled phases blocked on required inputs or incomplete status: **{s['phases_pending_required_inputs_n_total']}**",
        f"- Hard failures: **{s['hard_failures_n']}**",
        "",
        "## Per-run execution status",
        "",
        "| Run | Seed | Runner status | Baseline | Models complete | Enabled phases complete | Pending phases | Sensitivity | Contract |",
        "|---|---:|---|---|---:|---:|---:|---|---|",
    ]
    for row in report["run_rows"]:
        lines.append(
            f"| {row['run_id']} | {row.get('seed') if row.get('seed') is not None else '—'} | "
            f"{row.get('runner_status') or '—'} | {row['baseline_integrity']} | "
            f"{row['enabled_models_complete_n']}/{row['enabled_models_n']} | "
            f"{row['enabled_phases_complete_n']}/{row['enabled_phases_n']} | "
            f"{row['enabled_phases_pending_input_n']} | {row.get('decision_sensitivity_status') or '—'} | {row.get('contract_status') or '—'} |"
        )
    lines += ["", "## Detector / learned-model test metrics", ""]
    metrics = report.get("model_test_metrics_from_test_metrics_mean_std_csv", [])
    if metrics:
        metric_cols = [
            "model", "n_seeds", "precision_mean", "recall_mean", "f1_mean",
            "pr_auc_mean", "roc_auc_mean", "false_alarm_rate_mean",
        ]
        available = [column for column in metric_cols if any(column in row for row in metrics)]
        lines.append("| " + " | ".join(available) + " |")
        lines.append("| " + " | ".join(["---"] * len(available)) + " |")
        for metric_row in metrics:
            lines.append("| " + " | ".join(str(metric_row.get(col, "—")) for col in available) + " |")
    else:
        lines.append("No `test_metrics_mean_std.csv` artifact was found; this may be expected for a Twin-only refresh or a run without the multi-seed detector aggregator.")
    lines += [
        "",
        "Test metrics above are reported as stored by the runner. They are descriptive; this report does not use them to select models or policies.",
        "",
        "## AI Twin quality",
        "",
        "The pooled-output RMSE skill is `1 - RMSE(selected forecast) / RMSE(persistence)`. It is distinct from the arithmetic mean of individual-feature skill. Positive values improve on persistence; zero ties it; negative values underperform.",
        "",
        "| Run | Status | Selected validation skill (pooled) | Selected test skill (pooled) | CV folds | Forecaster counts | Input fingerprint | Test use guard |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for row in report["twin_by_run"]:
        lines.append(
            f"| {row['run_id']} | {row.get('quality_status') or row.get('status') or '—'} | "
            f"{_format_num(row.get('selected_pooled_validation_rmse_skill'))} | "
            f"{_format_num(row.get('selected_pooled_test_rmse_skill'))} | "
            f"{row.get('selection_cv_folds_completed') if row.get('selection_cv_folds_completed') is not None else '—'} | "
            f"`{json.dumps(row.get('selected_forecaster_counts', {}), sort_keys=True)}` | "
            f"{(row.get('training_input_fingerprint') or {}).get('training_target_matrix_sha256', 'unavailable')} | "
            f"{row.get('test_partition_used_for_fit_or_model_selection')} |"
        )
    stability = report.get("twin_feature_selection_stability", {})
    lines += [
        "",
        f"- Mean across run-level pooled test skills: **{_format_num(s.get('twin_mean_of_per_run_selected_pooled_test_rmse_skill'))}**",
        f"- Validation skill mean across runs: **{_format_num(s.get('twin_mean_of_per_run_selected_pooled_validation_rmse_skill'))}**",
        f"- Test metric caveat: `{s['twin_test_skill_interpretation']}`",
        f"- Actual Twin input tables found: **{s.get('feature_tables_found_n', 0)}**; distinct source-file hashes: **{s.get('feature_table_unique_hashes_n', 0)}**.",
        f"- Distinct training target-matrix fingerprints: **{s.get('twin_training_target_matrix_unique_hashes_n', 0)} / {s.get('twin_training_target_matrices_found_n', 0)}**; identical across runs: **{s.get('twin_training_target_matrices_identical_across_runs')}**. This fingerprints the exact target columns and training row indices used for Twin CV.",
        f"- Features selected in every run: `{', '.join(stability.get('selected_in_all_runs', [])) or 'none'}`",
        "- Rolling-CV model-level scores are pooled over all target features; selected-feature qualification scores have a different scope and must not be compared as if they were the same metric.",
        "",
        "### Per-feature Twin routing",
        "",
        "| Run | Feature | Selected forecaster | Selected train-CV skill | Candidate CV evidence |",
        "|---|---|---|---:|---|",
    ]
    for row in report["twin_by_run"]:
        for route in row.get("feature_routes", []):
            qualification = route.get("cv_qualification_by_model", {}) or {}
            details = []
            for model_name, evidence in qualification.items():
                if not isinstance(evidence, dict):
                    continue
                pooled = _format_num(evidence.get("pooled_oof_skill"))
                median = _format_num(evidence.get("median_fold_skill"))
                finite_folds = evidence.get("finite_fold_count", "—")
                passed = evidence.get("folds_meeting_skill_margin", "—")
                eligible = evidence.get("eligible", "—")
                details.append(f"{model_name}: eligible={eligible}, pooled={pooled}, median={median}, folds_pass={passed}/{finite_folds}")
            lines.append(
                f"| {row['run_id']} | {route.get('feature') or '—'} | {route.get('selected_forecaster') or '—'} | "
                f"{_format_num(route.get('selected_cv_skill'))} | {'; '.join(details) or '—'} |"
            )
    lines += [
        "",
        "### Rolling-CV score consistency across runs",
        "",
        "| Candidate | Pooled out-of-fold RMSE skill by run | Exactly identical across runs |",
        "|---|---|---|",
    ]
    for name, evidence in (s.get("pooled_cv_score_invariance_by_model", {}) or {}).items():
        lines.append(f"| {name} | `{json.dumps(evidence.get('scores_by_run', []))}` | {evidence.get('identical_across_runs')} |")
    lines += [
        "",
        "Identical CV aggregates are reported as a diagnostic for review, not automatically treated as a defect: seed variation may be outside the training folds. Check split-specific inputs before drawing a conclusion.",
        "",
        "## Post-hoc Twin refresh history",
        "",
    ]
    refresh_history = report.get("posthoc_twin_refresh_history", [])
    if refresh_history:
        lines += [
            "| Run | Patch | Refreshed at (UTC) | Selected test skill | Source features |",
            "|---|---|---|---:|---|",
        ]
        for event in refresh_history:
            lines.append(
                f"| {event.get('run_id', '—')} | {event.get('patch', '—')} | "
                f"{event.get('refreshed_at_utc', '—')} | "
                f"{_format_num(event.get('selected_forecast_test_skill'))} | "
                f"{event.get('source_features', '—')} |"
            )
    else:
        lines.append("No post-hoc Twin refresh events were recorded.")
    lines += [
        "",
        "## Enabled phase status",
        "",
        "| Run | Phase | Status | Reason |",
        "|---|---|---|---|",
    ]
    for phase in report["phases"]:
        if phase["enabled"]:
            reason = (phase.get("reason") or "").replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {phase['run_id']} | {phase['phase']} | {phase['status']} | {reason} |")
    lines += ["", "## Pending inputs / phases", ""]
    if report["pending_inputs_or_phases"]:
        for item in report["pending_inputs_or_phases"]:
            lines.append(f"- **{item['run_id']} / {item['phase']}** (`{item['status']}`): {item['reason']}")
    else:
        lines.append("No pending input-blocked phases were recorded.")
    lines += ["", "## Warnings and scientific-review flags", ""]
    if report.get("audit_warnings"):
        for warning in report["audit_warnings"]:
            lines.append(f"- **{warning['run_id']}**: {warning['warning']}")
    else:
        lines.append("No additional audit warnings were recorded.")
    lines += ["", "## Hard failures", ""]
    if report["hard_failures"]:
        lines.extend(f"- {failure}" for failure in report["hard_failures"])
    else:
        lines.append("No hard integrity failures were identified by this report.")
    lines += [
        "",
        "## Interpretation rules",
        "",
        "- `execution_state` describes artifact and integrity checks; it is not a scientific-success verdict.",
        "- `research_state` identifies missing inputs or incomplete enabled phases separately from hard failures.",
        "- A phase that needs external labels or another dataset remains pending; this report does not fabricate a result.",
        "- This report does not automatically validate scientific claims, select policies, alter model outputs, or promote test results into validation evidence.",
        "- The legacy suite `n_success` count is reported separately because it counts overall `complete` members and may be zero when phases are pending on inputs.",
        "",
    ]
    return "\n".join(lines)


def _format_num(value: Any) -> str:
    number = _finite(value)
    return "—" if number is None else f"{number:.4f}"


def write_report(path: str | Path, *, print_markdown: bool = False) -> dict[str, Path]:
    root = Path(path).resolve()
    report = build_report(root)
    is_suite = report["run_type"] == "multi_seed_suite"
    json_path = root / ("suite_report.json" if is_suite else "research_report.json")
    md_path = root / ("suite_report.md" if is_suite else "research_report.md")
    csv_path = root / ("suite_run_summary.csv" if is_suite else "research_run_summary.csv")
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(_md(report), encoding="utf-8")
    fields = [
        "run_id", "seed", "runner_status", "windows", "baseline_integrity",
        "feature_table_sha256", "feature_table_rows", "feature_table_columns",
        "enabled_models_n", "enabled_models_complete_n", "enabled_phases_n",
        "enabled_phases_complete_n", "enabled_phases_pending_input_n",
        "enabled_phases_failed_n", "contract_status", "decision_sensitivity_status",
        "decision_sensitivity_partition", "decision_sensitivity_policy_variants",
        "fixed_policy_counterfactual_status", "twin_status",
        "twin_selected_pooled_validation_skill", "twin_selected_pooled_test_skill",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["run_rows"])
    if print_markdown:
        print(_md(report))
        print(f"\nJSON report: {json_path}")
        print(f"CSV summary: {csv_path}")
    return {"json": json_path, "markdown": md_path, "csv": csv_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate one integrated report from existing research artifacts.")
    parser.add_argument("--suite", "--run", dest="path", required=True, type=Path,
                        help="research suite directory or single run directory")
    args = parser.parse_args(argv)
    try:
        paths = write_report(args.path, print_markdown=True)
        report = _json(paths["json"])
    except (FileNotFoundError, OSError, ValueError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")
    return 1 if isinstance(report, dict) and report.get("hard_failures") else 0

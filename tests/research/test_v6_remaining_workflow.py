from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.research.v6_development_workflow import (
    EXPECTED_INJECTION_FAMILIES,
    audit_injections,
    collect_predictions,
    detector_diagnostics,
    paired_risk_proxy,
    paired_volume_differences,
    summarize_counterfactual_artifacts,
    verify_frozen_baseline,
    workflow_readiness,
)
from scripts.run_v6_remaining_workflow import (
    _json as write_strict_json,
    detector_family_metric_scope,
    risk_calibration_condition_status,
    augment_injection_success_rows,
)


def _injection_rows(*, missing_preserve_ratio: bool = False):
    rows = []
    for i, family in enumerate(EXPECTED_INJECTION_FAMILIES):
        preserve = family == "SOCKPUPPET_CLUSTER"
        row = {
            "injection_id": f"inj-{i}",
            "seed": 1701,
            "anomaly_type": family,
            "target_window": 10 + i,
            "success": True,
            "preserve_volume": preserve,
        }
        if not (preserve and missing_preserve_ratio):
            row["volume_change_ratio"] = 0.0 if preserve else 0.1
            row["volume_preservation_success"] = True if preserve else False
        rows.append(row)
    return rows


def test_family_inventory_has_ten_unique_families():
    assert len(EXPECTED_INJECTION_FAMILIES) == 10
    assert len(set(EXPECTED_INJECTION_FAMILIES)) == 10


def test_frozen_baseline_verifier_reports_missing_and_intact_manifest(tmp_path):
    missing = verify_frozen_baseline(tmp_path, expected_count=2)
    assert missing["status"] == "blocked_missing_manifest"
    manifest = tmp_path / "experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json"
    manifest.parent.mkdir(parents=True)
    f1, f2 = tmp_path / "a.txt", tmp_path / "b.txt"
    f1.write_text("A", encoding="utf-8")
    f2.write_text("B", encoding="utf-8")
    import hashlib
    manifest.write_text(json.dumps({"hashes_sha256": {
        "a.txt": hashlib.sha256(b"A").hexdigest(),
        "b.txt": hashlib.sha256(b"B").hexdigest(),
    }}), encoding="utf-8")
    result = verify_frozen_baseline(tmp_path, expected_count=2)
    assert result["status"] == "passed"
    assert result["verified_hashes"] == 2
    f2.write_text("changed", encoding="utf-8")
    assert verify_frozen_baseline(tmp_path, expected_count=2)["status"] == "failed"


def test_injection_audit_checks_all_families_and_volume_ratios(tmp_path):
    (tmp_path / "injections.json").write_text(json.dumps(_injection_rows()), encoding="utf-8")
    summary, details = audit_injections(tmp_path, volume_tolerance=0.05)
    assert summary["families_observed"] == sorted(EXPECTED_INJECTION_FAMILIES)
    assert summary["families_missing"] == []
    assert summary["record_issue_count"] == 0
    assert summary["volume_preservation"]["ratio_over_tolerance_count"] == 0
    assert len(details) == 10


def test_injection_audit_does_not_pass_missing_volume_ratio(tmp_path):
    (tmp_path / "injections.json").write_text(json.dumps(_injection_rows(missing_preserve_ratio=True)), encoding="utf-8")
    summary, _ = audit_injections(tmp_path)
    assert summary["status"] == "complete_with_issues"
    assert summary["volume_preservation"]["status"] == "blocked_missing_per_record_ratios"


def test_prediction_collection_prefers_canonical_export_and_attaches_condition(tmp_path):
    condition = tmp_path / "volume_changing"
    evaluation = condition / "seed_1701" / "evaluation"
    evaluation.mkdir(parents=True)
    frame = pd.DataFrame([{"model": "m", "window_id": 1, "label": 0, "alert": 1}])
    frame.to_csv(evaluation / "model_window_predictions.csv", index=False)
    frame.assign(alert=0).to_csv(evaluation / "predictions.csv", index=False)
    merged, audit = collect_predictions({"volume_changing": condition})
    assert len(merged) == 1
    assert merged.iloc[0]["seed"] == 1701
    assert merged.iloc[0]["condition"] == "volume_changing"
    assert len(audit["artifacts"]) == 1


def test_detector_diagnostics_computes_fpr_without_tuning_thresholds():
    rows = []
    for i, (label, alert) in enumerate([(0, 1), (0, 0), (1, 1), (1, 0)]):
        rows.append({
            "condition": "volume_changing", "model": "traditional.fusion", "seed": 1701,
            "split": "test", "temporal_role": "stable_clean" if label == 0 else "active_anomaly",
            "family": "traditional", "label": label, "alert": alert,
            "score": float(i), "anomaly_types": "STAR_PATTERN" if label else "",
        })
    metrics, long_metrics, family_recall = detector_diagnostics(pd.DataFrame(rows))
    fpr = metrics[(metrics["model"] == "traditional.fusion") & (metrics["split"] == "test")]
    assert not fpr.empty
    assert (fpr["fpr"] == 0.5).any()
    assert not long_metrics.empty
    assert not family_recall.empty


def test_paired_volume_differences_matches_seed_model_and_condition():
    rows = []
    for condition, value in [("volume_changing", 0.4), ("volume_preserved", 0.2)]:
        rows.append({"condition": condition, "model": "m", "seed": 1701, "split": "test", "temporal_role": "stable_clean", "family": "traditional", "metric": "fpr", "value": value})
    paired, summary = paired_volume_differences(pd.DataFrame(rows))
    assert summary["status"] == "complete_descriptive"
    assert summary["matched_pairs"] == 1
    assert abs(float(paired.iloc[0]["difference_preserved_minus_changing"]) + 0.2) < 1e-9


def test_paired_risk_proxy_collapses_repeated_model_rows_per_window():
    rows = []
    for condition, risk in [("volume_changing", 0.7), ("volume_preserved", 0.5)]:
        for model in ("m1", "m2"):
            rows.append({"condition": condition, "seed": 1701, "window_id": 5, "model": model, "traditional_rule_based_risk_score": risk})
    frame, summary = paired_risk_proxy(pd.DataFrame(rows))
    assert summary["status"] == "descriptive_paired_risk_proxy"
    assert summary["matched_windows"] == 1
    assert abs(summary["mean_delta"] + 0.2) < 1e-9
    assert summary["independent_risk_impact_labels_available"] is False


def test_counterfactual_summary_does_not_double_count_agentic_csv_when_comparison_exists(tmp_path):
    comparison = tmp_path / "seed_1701" / "mitigation_comparison.csv"
    decisions = tmp_path / "seed_1701" / "agentic_decisions.csv"
    comparison.parent.mkdir(parents=True)
    row = {"window_id": 3, "accepted": True, "cf_evaluated": True, "action": "EDGE_PRUNING", "baseline_score": 1.0, "counterfactual_score": 0.5, "mitigation_score": 0.2}
    pd.DataFrame([row]).to_csv(comparison, index=False)
    pd.DataFrame([row, row]).to_csv(decisions, index=False)
    summary, detail = summarize_counterfactual_artifacts(tmp_path)
    assert summary["source_artifact_count"] == 1
    assert summary["n_decisions"] == 1
    assert summary["raw_accepted_count"] == 1
    assert summary["strict_verified_accept_count"] == 1
    assert len(detail) == 1


def test_readiness_never_claims_native_labels_or_confirmatory_pass():
    summary = workflow_readiness(
        injection={"families_observed": list(EXPECTED_INJECTION_FAMILIES)},
        detector_rows=10,
        cf={"status": "complete_descriptive", "raw_accepted_count": 10, "strict_verified_accept_count": 2},
        twin={"status": "PASS_HELDOUT_SKILL_WITH_CI", "confirmatory_gate_pass": False},
        lmstudio={"status": "runtime_verified"},
        agentic_summary={"status": "complete"},
        parity={"status": "differences_found"},
        cross_dataset={"status": "blocked"},
    )
    assert summary["ai_twin"]["development_skill_status"] == "PASS_HELDOUT_SKILL_WITH_CI"
    assert summary["ai_twin"]["confirmatory_gate_pass"] is False
    assert summary["independent_risk_impact_labels"] == "BLOCKED_NO_INDEPENDENT_LABELS"
    assert summary["native_temporal_social_anomaly_labels"] == "BLOCKED_NO_NATIVE_LABELS"
    assert summary["confirmatory_holdout"] == "NOT_RUN_BY_DESIGN_FREEZE_PROTOCOL_FIRST"


def test_strict_json_writer_sanitizes_nonfinite_numpy_values(tmp_path):
    path = tmp_path / "strict.json"
    write_strict_json(path, {"nan": float("nan"), "nested": {"inf": float("inf")}, "count": 3})
    parsed = json.loads(path.read_text(encoding="utf-8"))
    assert parsed == {"count": 3, "nan": None, "nested": {"inf": None}}


def test_risk_calibration_exit_code_alone_does_not_mark_valid_rows():
    result = risk_calibration_condition_status(
        {"returncode": 0},
        {"status": "complete_descriptive", "injected": {"status": "blocked_missing_risk_or_label_column", "by_split": {}}},
    )
    assert result["status"] == "blocked_no_valid_synthetic_labelled_risk_rows"
    assert result["valid_labelled_rows"] == 0
    assert result["independent_impact_labels_available"] is False


def test_risk_calibration_requires_real_split_rows_and_is_scoped_descriptive():
    result = risk_calibration_condition_status(
        {"returncode": 0},
        {"status": "complete_descriptive", "injected": {"by_split": {"test": {"n": 14, "status": "descriptive_proxy_not_probability_calibration"}}}},
    )
    assert result["status"] == "complete_descriptive"
    assert result["valid_labelled_rows"] == 14
    assert result["independent_impact_labels_available"] is False


def test_detector_metric_scope_does_not_invent_per_family_fpr():
    result = detector_family_metric_scope(4, 500)
    assert result["thresholds_changed"] is False
    assert result["prediction_rows"] == 500
    assert result["per_family_false_positive_rate"].startswith("NOT_COMPUTED")
    assert result["native_anomaly_labels_available"] is False

def test_workflow_phase_requirements_are_declared_before_any_read():
    import ast
    source = Path(__file__).resolve().parents[2] / "scripts" / "run_v6_remaining_workflow.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    refs = sorted((node.lineno, isinstance(node.ctx, ast.Store)) for node in ast.walk(main) if isinstance(node, ast.Name) and node.id == "phase_requirements")
    first_store = min((line for line, is_store in refs if is_store), default=10**9)
    first_load = min((line for line, is_store in refs if not is_store), default=10**9)
    assert first_store < first_load


def test_condition_aware_volume_audit_flags_missing_preservation_flag(tmp_path):
    rows = _injection_rows()
    for row in rows:
        row["preserve_volume"] = True
        row["volume_change_ratio"] = 0.0
        row["volume_preservation_success"] = True
        if row["anomaly_type"] == "SOCKPUPPET_CLUSTER":
            row.pop("preserve_volume", None)
            row.pop("volume_change_ratio", None)
            row.pop("volume_preservation_success", None)
    (tmp_path / "injections.json").write_text(json.dumps(rows), encoding="utf-8")
    summary, details = audit_injections(tmp_path, expected_preserve_volume=True)
    assert summary["status"] == "complete_with_issues"
    row = details[details["family"] == "SOCKPUPPET_CLUSTER"].iloc[0]
    assert "preserve_volume_flag_missing_for_condition_audit" in row["issues"]
    assert "preserve_requested_but_volume_ratio_missing" in row["issues"]


def test_injection_success_flag_is_derived_from_recorded_operation_effect_evidence():
    rows = augment_injection_success_rows([
        {"injection_id":"applied", "n_events_injected":2, "n_baseline_events_removed":0, "affected_nodes":[], "affected_edges":[]},
        {"injection_id":"no_effect", "n_events_injected":0, "n_baseline_events_removed":0, "affected_nodes":[], "affected_edges":[]},
    ])
    assert rows[0]["injection_success"] is True
    assert rows[1]["injection_success"] is False
    assert "not detector effectiveness" in rows[0]["injection_success_semantics"]

def test_existing_explicit_injection_success_flag_is_not_overwritten():
    row = {"injection_id":"explicit", "injection_success":False, "n_events_injected":3}
    augment_injection_success_rows([row])
    assert row["injection_success"] is False


def test_injection_audit_requires_explicit_application_success_flag(tmp_path):
    rows = _injection_rows()
    rows[0].pop("success", None)
    (tmp_path / "injections.json").write_text(json.dumps(rows), encoding="utf-8")
    summary, details = audit_injections(tmp_path)
    assert summary["status"] == "complete_with_issues"
    row = details.iloc[0]
    assert "injection_success_flag_missing" in row["issues"]

def test_main_workflow_help_does_not_require_repo_imports_before_argparse():
    import subprocess
    import sys
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_v6_remaining_workflow.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
    assert proc.returncode == 0
    assert "--seeds" in proc.stdout
    assert "--lm-model" in proc.stdout


def test_browser_static_contract_reports_source_only_and_never_manual_acceptance(tmp_path):
    from scripts.audit_v6_browser_static_contract import audit
    api = tmp_path / "app/api"
    api.mkdir(parents=True)
    (api / "server.py").write_text("\n".join([
        '@app.get("/")', '@app.get("/dashboard")', '@app.get("/monitor")',
        '@app.get("/api/health")', '@app.post("/api/replay/start")',
        '@app.post("/api/replay/pause")', '@app.post("/api/replay/resume")',
        '@app.post("/api/replay/stop")', '@app.post("/api/replay/reset")',
        '@app.get("/api/replay/status")', '@app.post("/api/replay/speed")',
    ]), encoding="utf-8")
    content = '\n'.join([f'<button id="btn-{name}"></button>' for name in ("start", "pause", "resume", "stop", "reset")]) + '\n' + '\n'.join([
        '/api/replay/start','/api/replay/pause','/api/replay/resume','/api/replay/stop','/api/replay/reset','/api/replay/speed'
    ])
    (api / "dashboard.html").write_text(content, encoding="utf-8")
    (api / "monitor.html").write_text(content, encoding="utf-8")
    result = audit(tmp_path)
    assert result["status"] == "pass_source_contract_only"
    assert result["source_level_only"] is True
    assert result["manual_browser_acceptance_performed"] is False


def test_browser_static_contract_fails_missing_replay_control(tmp_path):
    from scripts.audit_v6_browser_static_contract import audit
    api = tmp_path / "app/api"
    api.mkdir(parents=True)
    (api / "server.py").write_text("\n".join([
        '@app.get("/")', '@app.get("/dashboard")', '@app.get("/monitor")',
        '@app.get("/api/health")', '@app.post("/api/replay/start")',
        '@app.post("/api/replay/pause")', '@app.post("/api/replay/resume")',
        '@app.post("/api/replay/stop")', '@app.post("/api/replay/reset")',
        '@app.get("/api/replay/status")', '@app.post("/api/replay/speed")',
    ]), encoding="utf-8")
    content = '<button id="btn-start"></button> ' + ' '.join([
        '/api/replay/start','/api/replay/pause','/api/replay/resume','/api/replay/stop','/api/replay/reset','/api/replay/speed'
    ])
    (api / "dashboard.html").write_text(content, encoding="utf-8")
    (api / "monitor.html").write_text(content, encoding="utf-8")
    result = audit(tmp_path)
    assert result["status"] == "fail_source_contract"
    assert result["manual_browser_acceptance_performed"] is False


def test_volume_preservation_flag_comparison_uses_absolute_ratio(tmp_path):
    rows = [{
        "injection_id": "negative-small", "anomaly_type": "STAR_PATTERN", "target_window": 7,
        "success": True, "preserve_volume": True, "volume_change_ratio": -0.02,
        "volume_preservation_success": True,
    }, {
        "injection_id": "negative-large", "anomaly_type": "BRIDGE_NODE", "target_window": 8,
        "success": True, "preserve_volume": True, "volume_change_ratio": -0.20,
        "volume_preservation_success": False,
    }]
    (tmp_path / "injections.json").write_text(json.dumps(rows), encoding="utf-8")
    summary, detail = audit_injections(tmp_path, volume_tolerance=0.05, expected_preserve_volume=True)
    assert summary["volume_preservation"]["flag_disagreement_count"] == 0
    assert summary["volume_preservation"]["ratio_over_tolerance_count"] == 1
    assert detail["audit_pass"].tolist() == [True, False]

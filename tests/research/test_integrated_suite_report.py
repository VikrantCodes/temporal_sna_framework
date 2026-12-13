import json
from pathlib import Path

from app.research.suite_report import build_report, write_report


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_suite(tmp_path: Path) -> Path:
    root = tmp_path / "suite_demo"
    run = root / "seed_7"
    _write_json(root / "suite_summary.json", {
        "suite_id": "suite_demo",
        "n_success": 0,
        "n_requested": 1,
        "members": [{
            "seed": 7,
            "run_id": "seed_7",
            "status": "incomplete",
            "n_windows": 20,
            "frozen_baseline_integrity": {"status": "passed", "mismatches": []},
        }],
    })
    _write_json(run / "summary.json", {
        "status": "incomplete",
        "n_windows": 20,
        "remaining_phases": {
            "risk_learning": {"status": "pending_data", "enabled": True, "reason": "risk labels file required"}
        },
    })
    _write_json(run / "execution_contract.json", {
        "overall_status": "incomplete",
        "missing_core_artifacts": [],
        "enabled_models_not_complete": [],
        "enabled_phases_not_complete": ["risk_learning"],
        "failed_enabled_phases": [],
        "frozen_baseline": {"status": "passed", "verified_hashes": 61, "expected_hashes": 61, "mismatches": []},
        "benchmark": {"enabled": False},
        "models": {"ml.demo": {"enabled": True, "status": "complete", "score_artifact_exists": True, "score_artifact": "models/demo_scores.csv"}},
        "phases": {"risk_learning": {"enabled": True, "status": "pending_data", "reported_status": "pending_data", "reason": "risk labels file required"}},
    })
    _write_json(run / "manifest.json", {
        "config": {"risk_learning": {"enabled": True}, "benchmark": {"enabled": False}}
    })
    _write_json(run / "integrity" / "frozen_baseline_integrity.json", {
        "status": "passed", "verified_hashes": 61, "expected_hashes": 61, "mismatches": []
    })
    _write_json(run / "phases" / "remaining_phases.json", {
        "risk_learning": {"status": "pending_data", "enabled": True, "reason": "risk labels file required"}
    })
    _write_json(run / "risk_learning" / "risk_learning.json", {
        "status": "pending_data", "enabled": True, "reason": "risk labels file required"
    })
    (run / "models" / "demo_scores.csv").parent.mkdir(parents=True, exist_ok=True)
    (run / "models" / "demo_scores.csv").write_text("score\n0.5\n", encoding="utf-8")
    _write_json(run / "twin" / "twin_surrogate.json", {
        "status": "complete",
        "quality_status": "persistence_fallback_only",
        "target_features": ["x"],
        "candidate_model": {"test_rmse_skill_vs_persistence": -0.4},
        "persistence_baseline": {"test": {"rmse": 10.0}},
        "selection_cv": {
            "status": "complete", "method": "rolling_origin", "completed_folds": 3,
            "selection_used_validation_partition": False, "selection_used_test_partition": False,
            "candidate_models": {"ridge_residual": {"out_of_fold_rmse_skill_vs_persistence": 0.1}},
        },
        "selected_forecast": {
            "validation_rmse_skill_vs_persistence": 0.03,
            "test_rmse_skill_vs_persistence": 0.01,
            "selected_forecaster_counts": {"ridge_residual": 1, "persistence": 0},
            "selected_candidate_feature_count": 1,
            "persistence_fallback_feature_count": 0,
            "test_partition_used_for_fit_or_model_selection": False,
        },
        "test_evaluation_status": "diagnostic_after_prior_test_inspection",
    })
    return root


def test_integrated_report_separates_pending_inputs_from_hard_failures(tmp_path):
    root = _make_suite(tmp_path)
    report = build_report(root)

    assert report["execution_state"] == "core_outputs_written_with_no_hard_integrity_failures"
    assert report["research_state"] == "incomplete_pending_required_inputs_or_phases"
    assert report["summary"]["runs_found_n"] == 1
    assert report["summary"]["models_complete_n_total"] == 1
    assert report["summary"]["phases_pending_required_inputs_n_total"] == 1
    assert report["suite_success_counter_note"]
    assert report["twin_by_run"][0]["selected_pooled_test_rmse_skill"] == 0.01
    assert report["twin_by_run"][0]["raw_mlp_test_rmse_skill"] == -0.4


def test_write_report_creates_markdown_json_and_csv(tmp_path):
    root = _make_suite(tmp_path)
    paths = write_report(root)

    assert paths["json"].is_file()
    assert paths["markdown"].is_file()
    assert paths["csv"].is_file()
    md = paths["markdown"].read_text(encoding="utf-8")
    assert "AI Twin quality" in md
    assert "Pending inputs / phases" in md
    assert "does not automatically validate scientific claims" in md.lower()

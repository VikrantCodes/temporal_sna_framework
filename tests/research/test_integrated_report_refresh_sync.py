import json
from pathlib import Path

from app.research.suite_report import build_report, write_report
from audit_research_integration import audit_run
from test_integrated_suite_report import _make_suite, _write_json


def test_legacy_twin_refresh_records_are_metadata_not_phase_mismatches(tmp_path):
    root = _make_suite(tmp_path)
    run = root / "seed_7"

    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary.setdefault("posthoc_twin_refreshes", []).append({
        "patch": "temporal_sna_twin_rolling_cv_patch_v4",
        "refreshed_at_utc": "2026-10-12T18:55:32+00:00",
        "source_features": "representation/features.csv",
        "selected_forecast_test_skill": 0.007,
    })
    summary_path.write_text(json.dumps(summary))

    phase_path = run / "phases" / "remaining_phases.json"
    phases = json.loads(phase_path.read_text())
    phases["ai_twin_refresh_v2"] = {"patch": "v2", "refreshed_at_utc": "2026-10-12T17:00:00+00:00"}
    phases["ai_twin_refresh_v3"] = {"patch": "v3", "refreshed_at_utc": "2026-10-12T17:58:36+00:00"}
    phases["ai_twin_refresh_v4"] = {
        "patch": "temporal_sna_twin_rolling_cv_patch_v4",
        "refreshed_at_utc": "2026-10-12T18:55:32+00:00",
        "source_features": "representation/features.csv",
        "selected_forecast_test_skill": 0.007,
    }
    phase_path.write_text(json.dumps(phases))

    audit = audit_run(run)
    assert audit["checks"]["phase_status_synchronization"]["status"] == "passed"
    assert audit["checks"]["phase_status_synchronization"]["ignored_posthoc_refresh_marker_keys"] == [
        "ai_twin_refresh_v2", "ai_twin_refresh_v3", "ai_twin_refresh_v4"
    ]
    assert not any(str(f).startswith("phase_status_mismatch:") for f in audit["failures"])

    report = build_report(root)
    assert not any("phase_status_mismatch" in f for f in report["hard_failures"])
    phase_names = {p["phase"] for p in report["phases"]}
    assert not any(name.startswith("ai_twin_refresh_") for name in phase_names)
    markers = report["posthoc_twin_refresh_history"]
    assert len(markers) == 3
    assert {item["patch"] for item in markers} == {"v2", "v3", "temporal_sna_twin_rolling_cv_patch_v4"}


def test_report_renders_twin_metrics_and_uses_actual_rerun_feature_input(tmp_path):
    root = _make_suite(tmp_path)
    run = root / "seed_7"
    feature_path = run / "representation" / "features.csv"
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    feature_path.write_text("window_id,x\n0,1.0\n1,2.0\n2,3.0\n", encoding="utf-8")
    split_path = run / "evaluation" / "split.json"
    _write_json(split_path, {"train": [0, 1], "validation": [2], "test": [2]})

    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["posthoc_twin_refreshes"] = [{
        "patch": "v4",
        "refreshed_at_utc": "2026-10-12T18:55:32+00:00",
        "source_features": "representation/features.csv",
        "selected_forecast_test_skill": 0.01,
    }]
    summary_path.write_text(json.dumps(summary))

    report = build_report(root)
    assert report["twin_by_run"][0]["selected_pooled_validation_rmse_skill"] == 0.03
    assert report["twin_by_run"][0]["selected_pooled_test_rmse_skill"] == 0.01
    fingerprint = report["run_rows"][0]["twin_training_input_fingerprint"]
    assert fingerprint["status"] == "complete"
    assert fingerprint["source_feature_path"] == "representation/features.csv"
    assert fingerprint["train_index_count"] == 2

    paths = write_report(root)
    markdown = paths["markdown"].read_text(encoding="utf-8")
    # Before v2, the template looked up the wrong keys and printed em dashes.
    assert "| seed_7 | persistence_fallback_only | 0.0300 | 0.0100 |" in markdown
    assert "Post-hoc Twin refresh history" in markdown
    assert "training target-matrix fingerprints" in markdown.lower()


def test_twin_audit_uses_selected_hybrid_skill_not_raw_mlp_skill(tmp_path):
    root = _make_suite(tmp_path)
    run = root / "seed_7"
    phase_path = run / "phases" / "remaining_phases.json"
    phases = json.loads(phase_path.read_text())
    phases["ai_twin"] = {
        "status": "complete",
        "test_rmse_skill_vs_persistence": -0.20,
        "test": {"rmse": 12.0},
        "persistence_baseline": {"test": {"rmse": 10.0}},
        "selected_forecast": {
            "test_rmse_skill_vs_persistence": 0.01,
            "test": {"rmse": 9.9},
        },
        "test_evaluation_status": "diagnostic_after_prior_test_inspection",
    }
    phase_path.write_text(json.dumps(phases))
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary.setdefault("remaining_phases", {})["ai_twin"] = phases["ai_twin"]
    summary_path.write_text(json.dumps(summary))

    audit = audit_run(run)
    twin_check = audit["checks"]["ai_twin_baseline_comparison"]
    assert twin_check["skill_metric_source"] == "selected_forecast"
    assert twin_check["selected_forecast_test_rmse_skill_vs_persistence"] == 0.01
    assert twin_check["raw_mlp_candidate_test_rmse_skill_vs_persistence"] == -0.20
    assert "ai_twin:does_not_beat_persistence_baseline_on_test" not in audit["warnings"]
    assert "ai_twin:selected_forecast_gain_below_2pct_review_margin" in audit["warnings"]

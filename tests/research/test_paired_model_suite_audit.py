from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.audit_paired_model_suites import audit_paired_suites


def _make_run(suite: Path, *, preserve: bool, seed: int = 1701, ratio: float = 0.02, success: bool = True) -> None:
    run = suite / f"seed_{seed}"
    (run / "benchmark").mkdir(parents=True)
    (run / "evaluation").mkdir()
    (run / "models").mkdir()
    (run / "models" / "ml_isolation_forest_scores.csv").write_text("window_id,score\n0,0.1\n", encoding="utf-8")
    summary = {"run_id": f"run_{seed}", "status": "complete", "n_windows": 672}
    contract = {"overall_status": "complete", "models": {"ml.isolation_forest": {"enabled": True, "status": "complete", "score_artifact": "models/ml_isolation_forest_scores.csv", "score_artifact_exists": True}}}
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run / "execution_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({"config": {
        "run": {"artifact_root": str(suite)},
        "benchmark": {"enabled": True, "protocol": {"anomaly_families": ["EDGE_BURST"]},
                       "injection_templates": [{"anomaly_type": "EDGE_BURST", "severity": "medium", "preserve_volume": preserve}]},
        "models": {"ml.isolation_forest": {"enabled": True}},
    }}), encoding="utf-8")
    spec = {
        "injection_id": f"inj_{seed}_edge", "seed": seed, "anomaly_type": "EDGE_BURST",
        "severity": "medium", "mode": None, "target_window": 120, "start_window": 120,
        "end_window": 120, "duration_windows": 1, "persist_windows": 0, "partition": "test",
        "preserve_volume": preserve, "n_events_injected": 100,
        "n_baseline_events_removed": 0 if not preserve else 98,
        "net_event_change": 100 if not preserve else 2,
        "baseline_events_in_window": 200, "final_events_in_window": 300 if not preserve else 204,
        "volume_change_ratio": 0.5 if not preserve else ratio,
        "volume_preservation_success": False if not preserve else success,
    }
    (run / "benchmark" / "injections.json").write_text(json.dumps([spec]), encoding="utf-8")
    annotations = [{"window_id": 120, "positive": 1, "anomaly_types": ["EDGE_BURST"], "injection_ids": [spec["injection_id"]], "partitions": ["test"]}]
    (run / "benchmark" / "window_annotations.json").write_text(json.dumps(annotations), encoding="utf-8")
    with (run / "evaluation" / "model_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "split", "roc_auc", "pr_auc", "precision", "recall", "f1", "false_alarm_rate"])
        w.writeheader()
        w.writerow({"model": "ml.isolation_forest", "split": "test", "roc_auc": 0.60 if not preserve else 0.68, "pr_auc": 0.40 if not preserve else 0.49, "precision": 0.3, "recall": 0.2, "f1": 0.24, "false_alarm_rate": 0.05})


def test_paired_audit_checks_seeds_injections_labels_and_volume_tolerance(tmp_path: Path):
    primary, preserved = tmp_path / "primary", tmp_path / "preserved"
    primary.mkdir(); preserved.mkdir()
    _make_run(primary, preserve=False)
    _make_run(preserved, preserve=True, ratio=0.02, success=True)
    result = audit_paired_suites(primary, preserved, 0.05)
    assert result["status"] == "PASS"
    assert result["paired_seed_count"] == 1
    assert result["paired_protocol_compatible"] is True
    assert result["volume_preservation"]["passed_records"] == 1
    delta = next(r for r in result["aggregate_paired_test_metric_deltas"] if r["metric"] == "roc_auc")
    assert delta["mean_delta_preserved_minus_primary"] == 0.08


def test_paired_audit_fails_if_volume_preservation_record_exceeds_tolerance(tmp_path: Path):
    primary, preserved = tmp_path / "primary", tmp_path / "preserved"
    primary.mkdir(); preserved.mkdir()
    _make_run(primary, preserve=False)
    _make_run(preserved, preserve=True, ratio=0.07, success=False)
    result = audit_paired_suites(primary, preserved, 0.05)
    assert result["status"] == "FAIL"
    assert result["volume_preservation"]["failed_records"] == 1
    assert any("exceeds tolerance" in issue for issue in result["issues"])

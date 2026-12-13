from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.audit_model_expansion_suite import build_audit


def test_audit_reads_model_status_from_execution_contract_and_selects_test_split(tmp_path: Path):
    suite = tmp_path / "suite"
    run = suite / "seed_1701"
    (run / "models").mkdir(parents=True)
    (run / "evaluation").mkdir()
    (suite).mkdir(exist_ok=True)
    score_rel = "models/ml_isolation_forest_scores.csv"
    (run / score_rel).write_text("window_id,score\n0,0.1\n", encoding="utf-8")
    summary = {
        "run_id": "seed_1701",
        "status": "complete",
        "n_windows": 672,
        "models": {
            "ml.isolation_forest": {
                "fit_audit": {"policy": "chronological_train_only"},
                "threshold_source": "training_quantile",
            }
        },
    }
    contract = {
        "overall_status": "complete",
        "models": {
            "ml.isolation_forest": {
                "enabled": True,
                "status": "complete",
                "reason": None,
                "score_artifact": score_rel,
                "score_artifact_exists": True,
                "fit_partition": "chronological_train_only",
            }
        },
    }
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run / "execution_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    (suite / "suite_report.json").write_text(json.dumps({"execution_state": "execution_and_enabled_phases_complete", "research_state": "ready_for_scientific_review_not_automatically_validated", "summary": {"models_complete_n_total": 1}, "hard_failures": []}), encoding="utf-8")
    with (run / "evaluation" / "model_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "split", "roc_auc", "pr_auc", "precision", "recall", "f1", "false_alarm_rate", "status"])
        w.writeheader()
        w.writerow({"model": "ml.isolation_forest", "split": "validation", "roc_auc": 0.99, "pr_auc": 0.99, "precision": 0.9, "recall": 0.9, "f1": 0.9, "false_alarm_rate": 0.1, "status": "complete"})
        w.writerow({"model": "ml.isolation_forest", "split": "test", "roc_auc": 0.55, "pr_auc": 0.37, "precision": 0.0, "recall": 0.0, "f1": 0.0, "false_alarm_rate": 0.04, "status": "complete"})

    result = build_audit(suite, "test")
    assert result["run_count"] == 1
    run_row = result["runs"][0]
    model = next(m for m in run_row["models"] if m["model"] == "ml.isolation_forest")
    assert model["status"] == "complete"
    assert model["score_artifact_exists_on_disk"] is True
    assert model["fit_partition"] == "chronological_train_only"
    assert model["metrics"]["roc_auc"] == 0.55
    assert model["metrics"]["false_positive_rate"] == 0.04
    assert result["issues"] == []

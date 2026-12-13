from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.audit_threshold_transport import audit_suite


def test_threshold_transport_audit_detects_zero_test_alerts_without_tuning(tmp_path):
    suite = tmp_path / "suite"
    run = suite / "seed_1701"
    (run / "evaluation").mkdir(parents=True)
    (run / "models").mkdir()
    (run / "summary.json").write_text(json.dumps({
        "run_id": "run_1701",
        "status": "complete",
        "execution_contract": {"overall_status": "complete"},
        "models": {
            "ml.example": {
                "status": "complete", "family": "ml", "threshold": 0.9,
                "threshold_source": "validation_f1_constrained",
                "fit_audit": {"policy": "chronological_train_only"},
            }
        },
    }), encoding="utf-8")
    (run / "evaluation" / "split.json").write_text(json.dumps({
        "train": [0], "validation": [1, 2], "test": [3, 4],
    }), encoding="utf-8")
    with (run / "models" / "ml_example_scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["window_id", "score", "feature_view", "label"])
        writer.writeheader()
        writer.writerows([
            {"window_id": 0, "score": 0.2, "feature_view": "core", "label": 0},
            {"window_id": 1, "score": 0.8, "feature_view": "core", "label": 0},
            {"window_id": 2, "score": 0.7, "feature_view": "core", "label": 1},
            {"window_id": 3, "score": 0.4, "feature_view": "core", "label": 0},
            {"window_id": 4, "score": 0.5, "feature_view": "core", "label": 1},
        ])

    result = audit_suite(suite)
    model = result["runs"][0]["models"][0]

    assert result["status"] == "WARN"
    assert model["threshold"] == 0.9
    assert model["test"]["threshold_metrics"]["positives"] == 1
    assert model["test"]["threshold_metrics"]["predicted_positive"] == 0
    assert any("threshold is above the maximum test score" in warning for warning in model["warnings"])
    assert result["runs"][0]["thresholds_modified"] is False
    assert result["runs"][0]["test_labels_used_for_threshold_selection"] is False

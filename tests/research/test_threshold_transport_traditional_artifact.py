from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.audit_threshold_transport import audit_run


def test_traditional_detectors_use_shared_native_baseline_artifact(tmp_path: Path):
    run_dir = tmp_path / "seed_1701"
    (run_dir / "evaluation").mkdir(parents=True)
    (run_dir / "baseline").mkdir(parents=True)
    (run_dir / "summary.json").write_text(json.dumps({
        "run_id": "seed_1701",
        "status": "complete",
        "execution_contract": {"overall_status": "complete"},
        "models": {
            "traditional.zscore": {"status": "complete", "family": "traditional", "threshold": None},
            "traditional.ewma": {"status": "complete", "family": "traditional", "threshold": None},
            "traditional.fusion": {"status": "complete", "family": "traditional", "threshold": None},
        },
    }), encoding="utf-8")
    (run_dir / "evaluation" / "split.json").write_text(json.dumps({"validation": [0, 1], "test": [2, 3]}), encoding="utf-8")
    fields = ["window_id", "label", "zscore_score", "zscore_alert", "ewma_score", "ewma_alert", "fusion_score", "fusion_alert"]
    rows = [
        {"window_id": 0, "label": 0, "zscore_score": 0.1, "zscore_alert": 0, "ewma_score": 0.2, "ewma_alert": 0, "fusion_score": 0.15, "fusion_alert": 0},
        {"window_id": 1, "label": 1, "zscore_score": 0.9, "zscore_alert": 1, "ewma_score": 0.8, "ewma_alert": 1, "fusion_score": 0.85, "fusion_alert": 1},
        {"window_id": 2, "label": 0, "zscore_score": 0.3, "zscore_alert": 0, "ewma_score": 0.4, "ewma_alert": 0, "fusion_score": 0.35, "fusion_alert": 0},
        {"window_id": 3, "label": 1, "zscore_score": 0.8, "zscore_alert": 1, "ewma_score": 0.9, "ewma_alert": 1, "fusion_score": 0.85, "fusion_alert": 1},
    ]
    with (run_dir / "baseline" / "traditional_baseline_scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    report = audit_run(run_dir)
    assert report["status"] == "PASS"
    assert report["issues"] == []
    assert len(report["models"]) == 3
    zscore = next(model for model in report["models"] if model["model"] == "traditional.zscore")
    assert zscore["status"] == "native_alert_logic"
    assert zscore["threshold_transport_applicable"] is False
    assert zscore["test"]["threshold_metrics"]["predicted_positive"] == 1
    assert zscore["test"]["threshold_metrics"]["recall"] == 1.0

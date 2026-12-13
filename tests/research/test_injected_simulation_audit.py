from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.audit_injected_simulation import audit_simulation


def test_simulation_audit_recomputes_metrics_and_separates_mitigation_counts(tmp_path: Path):
    artifact_dir = tmp_path / "simulation"
    artifact_dir.mkdir()
    rows = [
        {"window_id": 0, "ground_truth_positive": 1, "anomaly_flag": "True", "decision_action": "EDGE_PRUNING", "mitigation_evaluated": "True", "mitigation_result_accepted": "True", "mitigation_accepted": "True"},
        {"window_id": 1, "ground_truth_positive": 0, "anomaly_flag": "False", "decision_action": "NO_ACTION", "mitigation_evaluated": "False", "mitigation_result_accepted": "True", "mitigation_accepted": "False"},
        {"window_id": 2, "ground_truth_positive": 1, "anomaly_flag": "", "decision_action": "NO_ACTION", "mitigation_evaluated": "False", "mitigation_result_accepted": "False", "mitigation_accepted": "False"},
    ]
    with (artifact_dir / "pipeline_window_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = {
        "simulation_id": "sim1", "run_id": "run1", "status": "COMPLETED",
        "source_events": 100, "injected_events": 5, "removed_baseline_events": 2,
        "counts": {"windows_processed": 3, "mitigation_proposed_windows": 1,
                   "pipeline_mitigation_accepted_windows": 2, "mitigation_evaluated_windows": 1,
                   "mitigation_accepted_windows": 1},
        "synthetic_detection_metrics": {"n_evaluable_windows": 2, "tp": 1, "fp": 0, "tn": 1, "fn": 0,
              "precision": 1.0, "recall": 1.0, "f1": 1.0, "false_positive_rate": 0.0},
    }
    (artifact_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    result = audit_simulation(artifact_dir)
    assert result["status"] == "PASS"
    assert result["recomputed_detection_metrics"]["tp"] == 1
    assert result["mitigation_accounting"]["raw_pipeline_accepted_windows_csv"] == 2
    assert result["mitigation_accounting"]["counterfactual_verified_accepted_windows_csv"] == 1
    assert result["source_event_arithmetic"]["source_plus_added_minus_removed"] == 103

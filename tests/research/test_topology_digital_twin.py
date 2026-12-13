from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import json

from app.research.topology_digital_twin import _skill_gate, run_topology_digital_twin


def _events():
    start = datetime(2022, 1, 1, tzinfo=timezone.utc)
    rows = []
    for window in range(45):
        for j in range(2 + (window % 4)):
            a = f"n{(window + j) % 12}"
            b = f"n{(window + j + 1 + (window % 3)) % 12}"
            rows.append(SimpleNamespace(
                timestamp=start + timedelta(hours=window, minutes=j),
                source_node=a, target_node=b, weight=1.0,
            ))
    return rows


def test_topology_twin_forecast_and_what_if_are_written(tmp_path):
    report = run_topology_digital_twin(_events(), tmp_path, window_seconds=3600, max_windows=None, lookback=3)
    assert report["status"] == "COMPLETE_REVIEW_REQUIRED"
    assert report["forecast_selection"]["selection_partition"] == "validation_only"
    assert report["native_anomaly_labels_available"] is False
    assert report["scientific_gate"]["status"] in {
        "PASS_HELDOUT_SKILL_WITH_CI", "FAIL_HELDOUT_SKILL_WITH_CI", "INCONCLUSIVE_HELDOUT_SKILL"
    }
    assert report["scientific_gate"]["test_partition_used_for_model_selection"] is False
    assert report["what_if"]["actual_graph_mutated"] is False
    assert len(report["per_metric_test_metrics"]) >= 10
    assert (tmp_path / "topology_state_windows.csv").is_file()
    assert (tmp_path / "topology_forecast_detail.csv").is_file()
    saved = json.loads((tmp_path / "topology_twin_report.json").read_text())
    assert saved["status"] == report["status"]


def test_twin_marks_small_smoke_input_as_insufficient_not_validated(tmp_path):
    report = run_topology_digital_twin(_events()[:4], tmp_path, window_seconds=3600, lookback=2)
    assert report["status"] == "SKIPPED_INSUFFICIENT_WINDOWS"
    assert report["scientific_gate"]["status"] == "INCONCLUSIVE_HELDOUT_SKILL"
    assert report["native_anomaly_labels_available"] is False


def test_twin_skill_gate_requires_bootstrap_interval_above_zero():
    assert _skill_gate(0.2, {"ci_95": [0.03, 0.35]})["status"] == "PASS_HELDOUT_SKILL_WITH_CI"
    assert _skill_gate(-0.1, {"ci_95": [-0.2, -0.01]})["status"] == "FAIL_HELDOUT_SKILL_WITH_CI"
    assert _skill_gate(0.03, {"ci_95": [-0.01, 0.08]})["status"] == "INCONCLUSIVE_HELDOUT_SKILL"

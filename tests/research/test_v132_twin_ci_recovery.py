from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

from app.research.topology_twin_runtime_bridge import (
    classify_skill_gate,
    compute_twin_skill_ci_from_artifacts,
    wrap_run_topology_digital_twin,
)


def _make_artifacts(root: Path, *, n=100, test_start=80, seed=21):
    rng = np.random.default_rng(seed)
    metrics = ["window_event_count", "window_density", "window_reciprocity"]
    state = pd.DataFrame({"window_index": np.arange(n)})
    values = {}
    for name in metrics:
        vals = rng.normal(size=n)
        state[name] = vals
        values[name] = vals
    state.to_csv(root / "topology_state_windows.csv", index=False)
    rows = []
    for metric in metrics:
        for wid in range(test_start, n):
            observed = float(values[metric][wid])
            predicted = observed + float(rng.normal(0, 0.03))
            persistence = observed + float(rng.normal(0, 0.8))
            rows.append({"window_index": wid, "metric": metric, "observed": observed, "predicted": predicted, "persistence_prediction": persistence})
    pd.DataFrame(rows).to_csv(root / "topology_forecast_detail.csv", index=False)
    return {
        "schema_version": "legacy_twin_report_without_ci",
        "status": "COMPLETE_REVIEW_REQUIRED",
        "n_windows": n,
        "lookback_windows": 4,
        "chronological_splits": {"train_windows": [0, 59], "validation_windows": [60, 79], "test_windows": [80, n-1]},
        "forecast_selection": {"selected_model": "ridge_alpha_10", "test_normalized_rmse": 0.5},
        "files": {"state_windows": "topology_state_windows.csv", "forecast_detail": "topology_forecast_detail.csv"},
        "native_anomaly_labels_available": False,
        "causal_intervention_effects_validated": False,
    }


def test_compute_ci_recovers_missing_ci_using_train_only_scaling(tmp_path):
    report = _make_artifacts(tmp_path)
    ci = compute_twin_skill_ci_from_artifacts(tmp_path, report, n_bootstrap=250, seed=42)
    assert ci["recovery_status"] == "recomputed_from_saved_heldout_predictions"
    assert ci["n_windows"] == 20
    assert ci["n_bootstrap_requested"] == 250
    assert ci["scale_fit_partition"]["n_target_rows"] == 56
    assert ci["skill_definition"].startswith("pooled RMSE skill across training-standardized")
    assert ci["skill"] > 0
    assert ci["ci_low"] > 0


def test_legacy_run_wrapper_injects_recovered_ci_and_persists_gate(tmp_path):
    report_seed = _make_artifacts(tmp_path)

    def legacy_twin(events, output_dir, *, lookback=4):
        return dict(report_seed)

    wrapped = wrap_run_topology_digital_twin(legacy_twin)
    result = wrapped([], tmp_path, bootstrap_samples=300, lookback=4)
    assert result["forecast_selection"]["moving_block_bootstrap_skill_ci"]["n_bootstrap_requested"] == 300
    assert result["skill_gate_status"] == "PASS_HELDOUT_SKILL_WITH_CI"
    assert (tmp_path / "topology_twin_report.json").is_file()
    assert (tmp_path / "topology_twin_gate.json").is_file()
    saved = json.loads((tmp_path / "topology_twin_report.json").read_text())
    assert saved["forecast_selection"]["moving_block_bootstrap_skill_ci"]["recovery_status"] == "recomputed_from_saved_heldout_predictions"
    assert saved["runtime_compatibility"]["bootstrap_effective_setting"] == "recomputed_from_saved_predictions"


def test_missing_artifacts_stay_inconclusive(tmp_path):
    ci = compute_twin_skill_ci_from_artifacts(tmp_path, {"n_windows": 100})
    gate = classify_skill_gate(ci)
    assert gate["status"] == "INCONCLUSIVE_HELDOUT_SKILL"
    assert gate["n_windows"] == 0
    assert gate["ci95_low"] is None


def test_classifier_requires_point_skill_and_positive_lower_bound():
    assert classify_skill_gate({"skill": 0.1, "ci_low": 0.01, "ci_high": 0.3, "n_windows": 20})["status"] == "PASS_HELDOUT_SKILL_WITH_CI"
    assert classify_skill_gate({"skill": None, "ci_low": 0.01, "ci_high": 0.3, "n_windows": 20})["status"] == "INCONCLUSIVE_HELDOUT_SKILL"
    assert classify_skill_gate({"skill": -0.1, "ci_low": 0.01, "ci_high": 0.3, "n_windows": 20})["status"] == "INCONCLUSIVE_HELDOUT_SKILL"


def test_duplicate_window_metric_rows_are_not_averaged(tmp_path):
    report = _make_artifacts(tmp_path)
    detail_path = tmp_path / "topology_forecast_detail.csv"
    df = pd.read_csv(detail_path)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df.to_csv(detail_path, index=False)
    ci = compute_twin_skill_ci_from_artifacts(tmp_path, report, n_bootstrap=150)
    assert ci["recovery_status"] == "blocked"
    assert "duplicate" in ci["recovery_reason"]


def test_state_file_missing_disallows_test_fitted_scale_fallback(tmp_path):
    report = _make_artifacts(tmp_path)
    (tmp_path / "topology_state_windows.csv").unlink()
    ci = compute_twin_skill_ci_from_artifacts(tmp_path, report)
    assert ci["recovery_status"] == "blocked"
    assert "training state table missing" in ci["recovery_reason"]

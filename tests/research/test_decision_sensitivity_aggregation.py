from __future__ import annotations

import pandas as pd
import pytest

from app.research.decision_sensitivity import (
    DEFAULT_SENSITIVITY_GRID,
    METRIC_COLUMNS,
    aggregate_development_summaries,
)


def test_aggregate_preserves_class_conditional_defer_rates_and_sample_counts(tmp_path):
    paths = []
    for index, (anomaly_defer, clean_defer) in enumerate(
        [(0.80, 0.10), (0.60, 0.20), (0.40, 0.30)], start=1
    ):
        row = {
            "policy_id": "policy_test",
            "action_score_threshold": 0.70,
            "no_action_score_threshold": 0.30,
            "min_decision_agreement": 0.67,
            "min_risk_score": 0.35,
            "risk_gate_mode": "level_and_score",
            "risk_gate_order": "score_first",
            "min_available_detectors": 2,
            "min_comparable_scores": 2,
            "actionable_risk_levels_json": '["medium","high","critical"]',
            "run_id": f"seed_{index}",
            "n_windows": 24,
            "n_labeled": 24,
            "n_anomalous": 12,
            "n_clean": 12,
            "n_policy_gate_pass": 4,
            "n_no_action": 2,
            "n_defer": 18,
            "anomaly_defer_rate": anomaly_defer,
            "clean_defer_rate": clean_defer,
        }
        for dimension, values in DEFAULT_SENSITIVITY_GRID.items():
            row.setdefault(dimension, values[0])
        for metric in METRIC_COLUMNS:
            row.setdefault(metric, 0.0)
        path = tmp_path / f"seed_{index}" / "collective_controller" / "decision_sensitivity" / "decision_sensitivity_summary.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(path, index=False)
        paths.append(path)

    aggregate = aggregate_development_summaries(paths, min_runs=3)
    assert len(aggregate) == 1
    result = aggregate.iloc[0]
    assert result["anomaly_defer_rate_mean"] == pytest.approx(0.60)
    assert result["clean_defer_rate_mean"] == pytest.approx(0.20)
    assert result["n_labeled_mean"] == 24
    assert result["n_anomalous_mean"] == 12
    assert result["n_clean_mean"] == 12
    assert result["development_runs_n"] == 3


def test_aggregate_metric_allowlist_includes_class_conditional_defer_rates():
    assert "anomaly_defer_rate" in METRIC_COLUMNS
    assert "clean_defer_rate" in METRIC_COLUMNS

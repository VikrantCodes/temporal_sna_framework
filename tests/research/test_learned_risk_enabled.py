import numpy as np
import pandas as pd
import pytest

from app.research.learned_risk import LearnedRiskExperiment


def _frame(n=60):
    t = np.arange(n, dtype=float)
    return pd.DataFrame({
        "window_id": 1000 + 3 * np.arange(n),
        "feature_a": np.sin(t / 5),
        "feature_b": np.cos(t / 7),
        "feature_c": t / n,
    })


def test_learned_risk_maps_noncontiguous_window_ids_and_uses_independent_labels(tmp_path):
    frame = _frame()
    labels_path = tmp_path / "risk_labels.csv"
    t = np.arange(len(frame), dtype=float)
    pd.DataFrame({"window_id": frame.window_id, "risk_score": 0.15 + 0.7 * t / len(frame)}).to_csv(labels_path, index=False)
    model = LearnedRiskExperiment({
        "enabled": True,
        "labels_path": str(labels_path),
        "independent_labels": True,
        "label_source": "synthetic independent fixture for unit testing",
        "n_estimators": 20,
        "random_state": 7,
    })
    result = model.run(frame, np.arange(0, 36), np.arange(36, 48), np.arange(48, 60))
    assert result["status"] == "complete"
    assert result["train_labeled_windows"] == 36
    assert result["validation"]["n"] == 12
    assert result["test"]["n"] == 12
    assert result["test_used_for_fit_or_model_selection"] is False
    assert "baseline_rmse" in result["test"]


def test_learned_risk_requires_explicit_independent_label_provenance(tmp_path):
    frame = _frame()
    labels_path = tmp_path / "risk_labels.csv"
    pd.DataFrame({"window_id": frame.window_id, "risk_score": np.linspace(0, 1, len(frame))}).to_csv(labels_path, index=False)
    model = LearnedRiskExperiment({"enabled": True, "labels_path": str(labels_path)})
    result = model.run(frame, np.arange(0, 36), np.arange(36, 48), np.arange(48, 60))
    assert result["status"] == "pending_data"
    assert result["reason"] == "independent_labels_not_declared"


def test_learned_risk_rejects_unknown_window_ids(tmp_path):
    frame = _frame()
    labels_path = tmp_path / "risk_labels.csv"
    pd.DataFrame({"window_id": [999999], "risk_score": [0.5]}).to_csv(labels_path, index=False)
    model = LearnedRiskExperiment({
        "enabled": True, "labels_path": str(labels_path), "independent_labels": True, "label_source": "fixture"
    })
    with pytest.raises(ValueError, match="absent from features"):
        model.run(frame, np.arange(0, 36), np.arange(36, 48), np.arange(48, 60))

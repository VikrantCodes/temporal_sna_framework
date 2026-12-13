from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from app.research.learned_risk import LearnedRiskExperiment
from app.research.twin_surrogate import TemporalTwinSurrogate
from sklearn.exceptions import ConvergenceWarning


class MemoryArtifacts:
    def __init__(self):
        self.json = {}
        self.frames = {}

    def write_json(self, name, value, category):
        self.json[name] = value

    def write_dataframe(self, name, frame, category):
        self.frames[name] = frame.copy()


def _frame(n=84):
    x = np.arange(n, dtype=float)
    return pd.DataFrame({
        "window_id": np.arange(n),
        "feature_a": np.sin(x / 4.0),
        "feature_b": np.cos(x / 7.0),
        "feature_c": x / max(n, 1),
        "start_time": [f"t{i}" for i in range(n)],
    })


def test_twin_enabled_path_supports_installed_sklearn_api():
    frame = _frame()
    artifacts = MemoryArtifacts()
    twin = TemporalTwinSurrogate({
        "enabled": True,
        "lookback": 3,
        "hidden_layers": [8],
        "max_targets": 3,
        "epochs": 300,
        "batch_size": 16,
        "random_state": 7,
    })
    train = np.arange(0, 50)
    validation = np.arange(50, 67)
    test = np.arange(67, 84)
    # This is an API/metric smoke test, not a convergence-quality experiment.
    # Suppress the expected small-fixture optimizer warning; full training runs
    # must still report and inspect convergence diagnostics.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        result = twin.run(frame, train, validation, test, artifacts)
    assert result["status"] == "complete"
    assert result["test"]["n"] > 0
    assert np.isfinite(result["test"]["rmse"])
    assert np.isfinite(result["persistence_baseline"]["test"]["rmse"])
    assert "test_rmse_skill_vs_persistence" in result
    assert all(i in set(train.tolist()) for i in result["train_target_indices"])
    assert result["test_partition_used_for_fit_or_model_selection"] is False
    assert "twin_surrogate.json" in artifacts.json
    assert "twin_test_predictions.csv" in artifacts.frames


def test_learned_risk_enabled_path_uses_labels_and_supports_sklearn_api(tmp_path):
    frame = _frame()
    labels_path = tmp_path / "risk_labels.csv"
    x = np.arange(len(frame), dtype=float)
    pd.DataFrame({"window_id": np.arange(len(frame)), "risk_score": 0.2 + 0.6 * (x / len(frame))}).to_csv(labels_path, index=False)
    experiment = LearnedRiskExperiment({
        "enabled": True,
        "labels_path": str(labels_path),
        "independent_labels": True,
        "label_source": "synthetic independent test fixture (unit test only)",
        "n_estimators": 12,
        "random_state": 7,
        "min_samples_leaf": 2,
    })
    result = experiment.run(frame, np.arange(0, 50), np.arange(50, 67), np.arange(67, 84))
    assert result["status"] == "complete"
    assert result["train"]["n"] == 50
    assert result["validation"]["n"] == 17
    assert result["test"]["n"] == 17
    assert np.isfinite(result["test"]["rmse"])

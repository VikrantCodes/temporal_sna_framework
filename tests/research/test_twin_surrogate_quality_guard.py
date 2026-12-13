from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from app.research.twin_surrogate import TemporalTwinSurrogate


class MemoryArtifacts:
    def __init__(self):
        self.json = {}
        self.frames = {}

    def write_json(self, name, value, category):
        self.json[name] = value

    def write_dataframe(self, name, frame, category):
        self.frames[name] = frame.copy()


def _fixture(n=84):
    x = np.arange(n, dtype=float)
    return pd.DataFrame({
        "window_id": np.arange(n),
        "feature_a": np.sin(x / 4.0),
        "feature_b": np.cos(x / 7.0),
        "feature_c": x / max(n, 1),
        "start_time": [f"t{i}" for i in range(n)],
    })


def test_route_selection_uses_validation_skill_per_feature():
    y = np.column_stack([np.arange(4, dtype=float), np.arange(4, dtype=float)])
    persistence = y - 1.0
    candidate = y.copy()
    candidate[:, 1] += 4.0

    selected, routes = TemporalTwinSurrogate._choose_feature_routes(
        y_validation=y,
        candidate_validation=candidate,
        persistence_validation=persistence,
        minimum_validation_skill=0.02,
        feature_names=["predictable", "not_predictable"],
    )

    assert selected.tolist() == [True, False]
    assert routes[0]["selected_forecaster"] == "residual_mlp"
    assert routes[1]["selected_forecaster"] == "persistence"
    assert routes[0]["candidate_validation_skill_by_model"]["residual_mlp"] > 0
    assert routes[1]["candidate_validation_skill_by_model"]["residual_mlp"] < 0


def test_route_selection_compares_mlp_ridge_and_persistence_using_validation_only():
    y = np.column_stack([np.arange(5, dtype=float)] * 3)
    persistence = y - 1.0

    mlp = y.copy()
    mlp[:, 0] += 5.0       # Bad for feature 0.
    mlp[:, 1] = y[:, 1]    # Best for feature 1.
    mlp[:, 2] += 4.0       # Bad for feature 2.

    ridge = y.copy()
    ridge[:, 0] = y[:, 0]  # Best for feature 0.
    ridge[:, 1] += 3.0     # Bad for feature 1.
    ridge[:, 2] += 4.0     # Bad for feature 2.

    routes, details = TemporalTwinSurrogate._choose_feature_routes_from_candidates(
        y_validation=y,
        candidates_validation={"residual_mlp": mlp, "ridge_residual": ridge},
        persistence_validation=persistence,
        minimum_validation_skill=0.02,
        feature_names=["ridge_wins", "mlp_wins", "persistence_wins"],
    )

    assert routes == ["ridge_residual", "residual_mlp", "persistence"]
    assert [row["selected_forecaster"] for row in details] == routes
    assert all("candidate_validation_skill_by_model" in row for row in details)



def test_rolling_cv_route_requires_pooled_skill_and_multiple_consistent_folds():
    y = np.column_stack([np.arange(6, dtype=float), np.arange(6, dtype=float)])
    persistence = y - 1.0
    candidate = y.copy()

    # Feature 0 clears the skill margin in two of three CV folds; feature 1
    # clears it in only one. The pooled forecasts themselves are perfect, so
    # the fold-consistency guard is what distinguishes the two routes.
    fold_skills = {
        "ridge_residual": [
            np.asarray([0.10, 0.10]),
            np.asarray([0.12, -0.10]),
            np.asarray([-0.25, -0.20]),
        ]
    }
    selected, routes = TemporalTwinSurrogate._choose_feature_routes_from_candidates(
        y_validation=y,
        candidates_validation={"ridge_residual": candidate},
        persistence_validation=persistence,
        minimum_validation_skill=0.02,
        feature_names=["consistent", "unstable"],
        candidate_fold_skills=fold_skills,
        minimum_fold_passes=2,
        selection_partition="train_rolling_origin_cv",
    )

    assert selected == ["ridge_residual", "persistence"]
    assert routes[0]["candidate_cv_qualification_by_model"]["ridge_residual"]["eligible"] is True
    assert routes[1]["candidate_cv_qualification_by_model"]["ridge_residual"]["eligible"] is False
    assert routes[0]["selection_partition"] == "train_rolling_origin_cv"


def test_twin_reports_raw_candidates_and_selected_forecast_separately_without_fragmentation():
    frame = _fixture()
    artifacts = MemoryArtifacts()
    twin = TemporalTwinSurrogate({
        "enabled": True,
        "lookback": 3,
        "hidden_layers": [8],
        "max_targets": 3,
        "epochs": 30,
        "batch_size": 16,
        "random_state": 7,
        # Forces persistence for every feature and verifies the safety fallback.
        "minimum_validation_skill": 1.01,
    })
    train = np.arange(0, 50)
    validation = np.arange(50, 67)
    test = np.arange(67, 84)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        result = twin.run(frame, train, validation, test, artifacts)

    assert not any(issubclass(w.category, pd.errors.PerformanceWarning) for w in caught)
    assert result["status"] == "complete"
    assert result["quality_status"] == "persistence_fallback_only"
    assert result["training_indices_restricted_to_training_partition"] is True
    assert result["test_partition_used_for_fit_or_model_selection"] is False
    assert result["internal_random_early_stopping"] is False
    assert result["selected_forecast"]["persistence_fallback_feature_count"] == 3
    assert result["selected_forecast"]["selected_candidate_feature_count"] == 0
    assert result["selected_forecast"]["test_rmse_skill_vs_persistence"] == 0.0
    assert result["candidate_models"]["ridge_residual"]["test"]
    assert result["selected_forecast"]["selected_forecaster_counts"]["persistence"] == 3

    saved = artifacts.frames["twin_test_predictions.csv"]
    for feature in ("feature_a", "feature_b", "feature_c"):
        assert f"pred_{feature}" in saved.columns
        assert f"candidate_pred_{feature}" in saved.columns
        assert f"ridge_pred_{feature}" in saved.columns
        assert f"persistence_{feature}" in saved.columns
        assert f"selected_{feature}" in saved.columns
        np.testing.assert_allclose(
            saved[f"selected_{feature}"].to_numpy(),
            saved[f"persistence_{feature}"].to_numpy(),
        )

    report = artifacts.json["twin_surrogate.json"]
    assert report["candidate_model"]["name"] == "residual_mlp"
    assert report["selected_forecast"]["selection_partition"] == "train_rolling_origin_cv"
    assert report["selected_forecast"]["validation_metrics_are_selection_biased"] is False
    assert report["candidate_models"]["ridge_residual"]["validation"]
    assert report["selection_cv"]["selection_used_validation_partition"] is False
    assert report["selection_cv"]["selection_used_test_partition"] is False
    assert report["selection_cv"]["completed_folds"] == 3
    assert report["selection_cv"]["status"] == "complete"
    json.dumps(report)  # Reports must remain JSON-serializable for artifact output.
    assert all(
        fold["last_evaluation_index"] < 50
        for fold in report["selection_cv"]["folds"]
    )

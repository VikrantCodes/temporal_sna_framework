from __future__ import annotations

import numpy as np
import pytest

from app.models.registry import get_model, list_models


def test_hbos_is_registered_and_anomaly_scores_are_oriented_correctly():
    rng = np.random.default_rng(2026)
    train = rng.normal(0.0, 1.0, size=(500, 4))
    normal = rng.normal(0.0, 1.0, size=(32, 4))
    anomaly = np.asarray([[8.0, 0.0, 0.0, 0.0], [-9.0, 0.0, 0.0, 0.0]])
    model = get_model("ml.histogram_outlier_score", {"n_bins": 10, "smoothing": 0.5})
    model.fit(train)
    scores = model.score_samples(np.vstack([normal, anomaly]))
    assert scores.shape == (34,)
    assert np.isfinite(scores).all()
    assert float(np.min(scores[-2:])) > float(np.median(scores[:32]))
    assert model.metadata()["score_direction"] == "higher_is_more_anomalous"
    assert model.metadata()["fit_partition"] == "caller_supplied_clean_training_rows"
    assert "ml.histogram_outlier_score" in {x["name"] for x in list_models()}


def test_hbos_is_deterministic_and_records_effective_bin_count():
    rng = np.random.default_rng(11)
    train = rng.normal(size=(36, 3))
    query = rng.normal(size=(12, 3))
    a = get_model("ml.histogram_outlier_score", {"n_bins": 10}).fit(train)
    b = get_model("ml.histogram_outlier_score", {"n_bins": 10}).fit(train)
    np.testing.assert_allclose(a.score_samples(query), b.score_samples(query))
    assert a.metadata()["n_bins_effective"] == 6


@pytest.mark.parametrize("bad", [np.asarray([1.0, 2.0]), np.ones((3, 2)), np.asarray([[1.0, np.nan]] * 5)])
def test_hbos_rejects_invalid_training_data(bad):
    model = get_model("ml.histogram_outlier_score")
    with pytest.raises(ValueError):
        model.fit(bad)


def test_hbos_rejects_feature_mismatch():
    model = get_model("ml.histogram_outlier_score").fit(np.ones((10, 3)))
    with pytest.raises(ValueError, match="expected 3 features"):
        model.score_samples(np.ones((2, 2)))

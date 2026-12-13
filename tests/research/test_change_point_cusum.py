import numpy as np
import pytest

from app.models.ml.change_point_cusum import ChangePointCUSUM
from app.models.registry import get_model, list_models


def test_cusum_scores_persistent_distribution_shift_above_clean_reference():
    rng = np.random.default_rng(9)
    train = rng.normal(0.0, 1.0, size=(100, 4))
    sequence = np.vstack([train[:20], rng.normal(3.0, 0.2, size=(15, 4))])
    model = ChangePointCUSUM({"reference_drift": 0.5}).fit(train)
    scores = model.score_samples(sequence)
    assert scores.shape == (35,)
    assert np.isfinite(scores).all()
    assert scores[-1] > scores[19]


def test_cusum_is_registered_and_enforces_feature_shape():
    assert "ml.change_point_cusum" in {row["name"] for row in list_models()}
    model = get_model("ml.change_point_cusum", {})
    model.fit(np.arange(40, dtype=float).reshape(10, 4))
    with pytest.raises(ValueError, match="expected 4 features"):
        model.score_samples(np.zeros((2, 3)))


def test_cusum_rejects_nan_input_instead_of_silently_filling_it():
    model = ChangePointCUSUM({}).fit(np.ones((5, 2)))
    with pytest.raises(ValueError, match="finite"):
        model.score_samples(np.array([[np.nan, 0.0]]))


def test_windowed_cusum_score_decays_after_shift_leaves_trailing_window():
    rng = np.random.default_rng(19)
    train = rng.normal(0.0, 1.0, size=(120, 4))
    pre = rng.normal(0.0, 1.0, size=(20, 4))
    shift = rng.normal(3.0, 0.2, size=(15, 4))
    recovery = rng.normal(0.0, 1.0, size=(35, 4))
    sequence = np.vstack([pre, shift, recovery])
    model = ChangePointCUSUM({"reference_drift": 0.5, "score_mode": "windowed", "window_size": 10}).fit(train)
    scores = model.score_samples(sequence)
    assert scores[34] > scores[-1]
    assert np.max(scores[-10:]) < scores[34]
    assert model.metadata()["algorithm_version"] == 2


def test_legacy_streaming_mode_is_explicit_and_remains_available():
    rng = np.random.default_rng(29)
    train = rng.normal(0.0, 1.0, size=(80, 3))
    values = np.vstack([rng.normal(0.0, 1.0, size=(10, 3)), rng.normal(2.0, 0.2, size=(10, 3))])
    model = ChangePointCUSUM({"score_mode": "streaming"}).fit(train)
    scores = model.score_samples(values)
    assert np.isfinite(scores).all()
    assert model.metadata()["algorithm_version"] == 1

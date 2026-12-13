import numpy as np
import pytest


def test_robust_covariance_scores_outlier_higher_than_center():
    pytest.importorskip("sklearn")
    from app.models.ml.robust_covariance import RobustCovarianceModel
    rng = np.random.default_rng(73)
    clean = rng.normal(0, 0.5, size=(100, 4))
    model = RobustCovarianceModel({"max_fit_samples": 100, "random_state": 19})
    model.fit(clean)
    scores = model.score_samples(np.vstack([np.zeros((1, 4)), np.full((1, 4), 8.0)]))
    assert scores.shape == (2,)
    assert np.isfinite(scores).all()
    assert scores[1] > scores[0]
    assert model.metadata()["score_direction"] == "higher_is_more_anomalous"


def test_robust_covariance_rejects_nonfinite_input():
    pytest.importorskip("sklearn")
    from app.models.ml.robust_covariance import RobustCovarianceModel
    with pytest.raises(ValueError, match="non-finite"):
        RobustCovarianceModel().fit([[1.0, float("nan")], [2.0, 3.0], [3.0, 4.0]])

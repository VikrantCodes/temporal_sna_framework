from __future__ import annotations

import pandas as pd
import numpy as np

from analyze_detector_fusion_ablation import family_balanced_score, equal_model_score, _auc


def test_family_balanced_aggregation_gives_each_family_equal_weight():
    scores = pd.DataFrame({
        "traditional.zscore": [1.0, 0.0],
        "traditional.ewma": [1.0, 0.0],
        "traditional.fusion": [1.0, 0.0],
        "ml.svm": [0.0, 1.0],
        "dl.lstm": [0.0, 1.0],
    })
    families = {
        "traditional.zscore": "traditional",
        "traditional.ewma": "traditional",
        "traditional.fusion": "traditional",
        "ml.svm": "ml",
        "dl.lstm": "dl",
    }
    result = family_balanced_score(scores, families)
    expected = pd.Series([1.0 / 3.0, 2.0 / 3.0])
    assert np.allclose(result.to_numpy(), expected.to_numpy())


def test_excluding_model_recomputes_family_mean():
    scores = pd.DataFrame({
        "traditional.zscore": [1.0, 0.0],
        "traditional.ewma": [0.0, 1.0],
        "dl.lstm": [0.8, 0.2],
    })
    families = {
        "traditional.zscore": "traditional",
        "traditional.ewma": "traditional",
        "dl.lstm": "dl",
    }
    result = family_balanced_score(scores, families, excluded_models={"traditional.ewma"})
    expected = pd.Series([0.9, 0.1])
    assert np.allclose(result.to_numpy(), expected.to_numpy())


def test_equal_weight_score_skips_missing_values():
    scores = pd.DataFrame({"a": [0.2, np.nan], "b": [0.6, 0.8]})
    result = equal_model_score(scores)
    assert np.allclose(result.iloc[0], 0.4)
    assert np.allclose(result.iloc[1], 0.8)


def test_auc_requires_both_label_classes():
    assert _auc([0, 0, 0], [0.1, 0.2, 0.3]) is None
    assert _auc([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.8]) == 1.0

from __future__ import annotations

import numpy as np
import pytest

from app.research.evidence_adapter import evidence_for_scores
from app.research.score_normalizer import TrainingPercentileNormalizer


def test_training_percentile_normalizer_preserves_rank_and_direction():
    normalizer = TrainingPercentileNormalizer().fit([0.0, 1.0, 2.0, 3.0, 4.0])
    values = normalizer.transform([0.0, 2.0, 4.0, 10.0])
    assert values.tolist() == pytest.approx([0.2, 0.6, 1.0, 1.0])

    reversed_normalizer = TrainingPercentileNormalizer(higher_is_more_anomalous=False).fit(
        [0.0, 1.0, 2.0, 3.0, 4.0]
    )
    reversed_values = reversed_normalizer.transform([0.0, 4.0])
    assert reversed_values.tolist() == pytest.approx([0.8, 0.0])


def test_training_percentile_normalizer_rejects_too_few_reference_scores():
    with pytest.raises(ValueError, match="at least"):
        TrainingPercentileNormalizer(min_reference_samples=4).fit([1.0, 2.0, np.nan])


def test_evidence_adapter_marks_nonfinite_scores_unavailable_and_records_method():
    normalizer = TrainingPercentileNormalizer().fit([0.0, 1.0, 2.0, 3.0])
    rows = evidence_for_scores(
        window_ids=[4, 5, 6],
        scores=[0.5, 2.5, np.nan],
        model_name="model-x",
        family="ml",
        normalizer=normalizer,
        decisions=[False, True, False],
    )
    assert len(rows) == 3
    assert rows[0].score_comparable is True
    assert rows[0].metadata["score_normalizer"]["method"] == "training_reference_percentile"
    assert rows[1].normalized_score > rows[0].normalized_score
    assert rows[2].available is False
    assert rows[2].decision is None
    assert rows[2].reason == "non_finite_score"


def test_evidence_adapter_validates_array_lengths():
    normalizer = TrainingPercentileNormalizer().fit([1, 2, 3, 4])
    with pytest.raises(ValueError, match="equal length"):
        evidence_for_scores(
            window_ids=[1, 2], scores=[1.0], model_name="m", family="ml", normalizer=normalizer
        )

import numpy as np

from app.research.score_audit import audit_score_orientation, score_orientation_not_evaluated_row


def test_orientation_audit_flags_inverted_validation_ranking_without_flipping():
    y = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    scores = np.asarray([0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.4], dtype=float)
    row = audit_score_orientation(scores, y, range(len(y)), detector="synthetic")
    assert row["validation_roc_auc_declared_direction"] < 0.01
    assert row["validation_roc_auc_reversed_diagnostic_only"] > 0.99
    assert row["automatic_score_flip"] is False
    assert row["status"] == "possible_score_orientation_or_model_failure"


def test_orientation_audit_masks_warmup_nan_scores_and_unlabeled_rows():
    y = np.asarray([0, 0, 1, 1, np.nan], dtype=float)
    scores = np.asarray([np.nan, 0.1, 0.8, 0.9, 0.5], dtype=float)
    row = audit_score_orientation(scores, y, range(5), detector="synthetic")
    assert row["n_validation_finite"] == 3
    assert row["status"] in {"declared_direction_not_obviously_inverted", "weak_validation_discrimination"}


def test_not_evaluated_score_orientation_row_is_explicit_without_labels():
    row = score_orientation_not_evaluated_row(
        status="not_evaluated_no_ground_truth_labels",
        reason="No ground-truth labels were configured for this run.",
    )
    assert row["detector"] == "__run_level__"
    assert row["declared_direction"] == "not_evaluated"
    assert row["status"] == "not_evaluated_no_ground_truth_labels"
    assert row["n_validation_finite"] == 0
    assert row["validation_roc_auc_declared_direction"] is None
    assert row["validation_roc_auc_reversed_diagnostic_only"] is None
    assert row["automatic_score_flip"] is False
    assert "No ground-truth labels" in row["reason"]


def test_no_scored_detectors_is_not_misreported_as_orientation_pass():
    row = score_orientation_not_evaluated_row(
        status="not_evaluated_no_scored_detectors",
        reason="No detector scores were available.",
    )
    assert row["status"] == "not_evaluated_no_scored_detectors"
    assert row["validation_roc_auc_declared_direction"] is None
    assert row["automatic_score_flip"] is False

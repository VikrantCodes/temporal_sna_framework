"""Guard against validation-label leakage and derived-signal double counting."""
from __future__ import annotations

import numpy as np

from app.research.orchestrator import (
    controller_training_threshold,
    include_in_collective_evidence,
    threshold_decisions,
)


def test_controller_threshold_is_computed_from_training_scores_only():
    train_scores = np.arange(100, dtype=float)
    # Function intentionally accepts no validation labels or validation scores.
    assert controller_training_threshold(train_scores, 0.95) == np.quantile(train_scores, 0.95)


def test_controller_threshold_ignores_nonfinite_training_scores():
    scores = np.array([0.0, 1.0, 2.0, 3.0, np.nan, np.inf])
    assert controller_training_threshold(scores, 0.50) == 1.5


def test_controller_decisions_mark_only_finite_scores():
    scores = np.array([np.nan, -np.inf, 0.2, 0.8, np.inf])
    decisions = threshold_decisions(scores, 0.5)
    assert decisions.tolist() == [0, 0, 0, 1, 0]


def test_derived_traditional_fusion_remains_baseline_only_not_collective_vote():
    assert not include_in_collective_evidence("traditional.fusion")
    assert include_in_collective_evidence("traditional.zscore")
    assert include_in_collective_evidence("traditional.ewma")
    assert include_in_collective_evidence("dl.lstm_autoencoder")
    assert include_in_collective_evidence("gnn.temporal_gnn")

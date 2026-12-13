"""Regression tests for the orchestrator audit patches."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.research.benchmark_plan import build_benchmark_plan
from app.research.calibration import select_validation_threshold
from app.research.evaluation import evaluate_alerts, evaluate_anomaly_types, evaluate_scores
from app.research.orchestrator import ResearchOrchestrator


def test_nan_labels_are_dropped_not_cast_to_garbage():
    scores = np.linspace(0, 1, 8)
    labels = np.array([0, 0, 0, np.nan, 1, 0, 0, 1], dtype=float)
    m = evaluate_scores(scores, labels, 0.5)
    assert m["n"] == 7 and m["positives"] == 2 and m["negatives"] == 5
    a = evaluate_alerts((scores >= 0.5).astype(int), labels, scores)
    assert a["n"] == 7 and a["positives"] == 2
    r = select_validation_threshold(scores, labels)
    assert r.n_validation == 7


def test_per_type_negatives_exclude_other_families():
    scores = np.array([.1, .1, .9, .1, .9, .1, .1, .1])
    labels = np.array([0, 0, 1, 0, 1, 0, 0, 0])
    types = [[], [], ["A"], [], ["B"], [], [], []]
    rows = {r["anomaly_type"]: r for r in evaluate_anomaly_types(scores, labels, types, range(8), threshold=0.5)}
    for t in ("A", "B"):
        assert rows[t]["precision"] == 1.0 and rows[t]["false_alarm_count"] == 0
        assert rows[t]["n_excluded_other_types"] == 1
    legacy = {r["anomaly_type"]: r for r in evaluate_anomaly_types(
        scores, labels, types, range(8), threshold=0.5, exclude_other_types=False)}
    assert legacy["A"]["precision"] == 0.5


def test_load_labels_marks_missing_windows_nan(tmp_path):
    p = tmp_path / "labels.csv"
    pd.DataFrame({"window_id": [0, 1, 2, 4], "label": [0, 0, 1, 0]}).to_csv(p, index=False)
    out = ResearchOrchestrator._load_labels(str(p), 5)
    assert np.isnan(out[3]) and out[2] == 1


def _bench():
    return ResearchOrchestrator.load_config("app/config/research.yaml")["benchmark"]


@pytest.mark.parametrize("n,feasible", [(20, False), (50, False), (100, False), (110, True), (150, True)])
def test_planner_feasibility_matches_guard_assumption(n, feasible):
    try:
        build_benchmark_plan(_bench(), n_windows=n)
        ok = True
    except (ValueError, AssertionError):
        ok = False
    assert ok is feasible


def test_overlay_deep_merge_keeps_benchmark_and_enables_phases(tmp_path):
    ov = tmp_path / "ov.yaml"
    ov.write_text("ai_twin:\n  enabled: true\nbenchmark:\n  tolerance: 3\n", encoding="utf-8")
    cfg = ResearchOrchestrator.load_config("app/config/research.yaml", overlays=[ov])
    assert cfg["ai_twin"]["enabled"] is True
    assert cfg["benchmark"]["tolerance"] == 3
    assert cfg["benchmark"]["protocol"]["name"] == "balanced_all_types_v1"  # nested keys survive
    assert cfg["dataset"]["adapter"] == "higgs"                              # base survives


def test_shipped_remaining_overlay_loads_disabled():
    cfg = ResearchOrchestrator.load_config("app/config/research.yaml", overlays=["research_remaining.yaml"])
    assert cfg["mitigation_research"]["enabled"] is False
    assert cfg["ai_twin"]["lookback"] == 4

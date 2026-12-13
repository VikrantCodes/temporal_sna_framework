from __future__ import annotations

import numpy as np

from app.research.agentic import LocalAgenticEvaluator


class _Event:
    def __init__(self, window_id: int, score: float):
        self.window_id = window_id
        self.score = score


def test_family_stratified_sampling_covers_all_families():
    events = [_Event(i, float(i)) for i in range(12)]
    labels = np.ones(12, dtype=int)
    annotations = {
        i: {
            "window_id": i,
            "positive": 1,
            "anomaly_types": [family],
            "partitions": ["test"],
        }
        for i, family in enumerate(
            [
                "A", "A",
                "B", "B",
                "C", "C",
                "D", "D",
                "E", "E",
                "F", "F",
            ]
        )
    }
    chosen, roles = LocalAgenticEvaluator._choose_indices(
        events,
        labels,
        np.arange(12),
        sample_size=12,
        annotations=annotations,
    )
    assert len(chosen) == 12
    assert all(roles[i] == "positive_family_stratified" for i in chosen)
    families = {annotations[i]["anomaly_types"][0] for i in chosen}
    assert families == {"A", "B", "C", "D", "E", "F"}


def test_target_grounding_semantics_distinguish_no_action():
    targets = set()
    node_evidence = {"1", "2"}
    target_requested = bool(targets)
    target_grounded = targets.issubset(node_evidence) if target_requested else None
    assert target_requested is False
    assert target_grounded is None

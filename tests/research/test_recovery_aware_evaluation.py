from __future__ import annotations

import numpy as np

from app.research.recovery_aware_evaluation import (
    ROLE_ACTIVE,
    ROLE_ACTIVE_DURING_RECOVERY,
    ROLE_RECOVERY_ONLY,
    ROLE_STABLE_CLEAN,
    build_temporal_window_roles,
    recovery_adjusted_family_metrics,
    recovery_adjusted_overall_metrics,
    recovery_aware_operating_rates,
)


def _annotations(n=50):
    rows = [
        {"window_id": i, "positive": 0, "anomaly_types": [], "injection_ids": [], "partitions": []}
        for i in range(n)
    ]
    # Injection A is active through the label tolerance, at [5, 8].
    for i in range(3, 9):
        rows[i]["positive"] = 1
        rows[i]["anomaly_types"] = ["A"]
    # Injection B active labels overlap A's theoretical recovery support.
    for i in range(18, 23):
        rows[i]["positive"] = 1
        rows[i]["anomaly_types"] = ["B"]
    # Expected recovery-only labels are represented as the existing annotator does.
    for i in range(9, 18):
        rows[i]["recovery"] = True
        rows[i]["recovery_for_families"] = ["A"]
        rows[i]["recovery_for_ids"] = ["inj-A"]
    for i in range(23, 41):
        rows[i]["recovery"] = True
        rows[i]["recovery_for_families"] = ["B"]
        rows[i]["recovery_for_ids"] = ["inj-B"]
    return rows


def test_role_builder_marks_active_recovery_overlap_separately_from_recovery_only():
    annotations = _annotations()
    records = [
        {"injection_id": "inj-A", "anomaly_type": "A", "start_window": 5, "end_window": 6, "partition": "validation"},
        {"injection_id": "inj-B", "anomaly_type": "B", "start_window": 20, "end_window": 20, "partition": "validation"},
    ]
    roles, overlaps, audit = build_temporal_window_roles(
        annotations, records, tolerance=2, forward_support=20,
    )
    by_id = roles.set_index("window_id")["temporal_role"].to_dict()
    assert by_id[4] == ROLE_ACTIVE
    assert by_id[10] == ROLE_RECOVERY_ONLY
    assert by_id[19] == ROLE_ACTIVE_DURING_RECOVERY
    assert by_id[45] == ROLE_STABLE_CLEAN
    assert len(overlaps) == 5  # B active labels overlap A's recovery support
    assert audit["recovery_annotation_mismatches_n"] == 0


def test_recovery_adjusted_metrics_exclude_recovery_and_active_overlap_controls():
    annotations = _annotations()
    records = [
        {"injection_id": "inj-A", "anomaly_type": "A", "start_window": 5, "end_window": 6, "partition": "validation"},
        {"injection_id": "inj-B", "anomaly_type": "B", "start_window": 20, "end_window": 20, "partition": "validation"},
    ]
    roles, _, _ = build_temporal_window_roles(annotations, records, tolerance=2, forward_support=20)
    labels = np.asarray([row["positive"] for row in annotations], dtype=float)
    scores = np.linspace(0.0, 1.0, len(labels))
    alerts = (scores > 0.7).astype(int)
    idx = np.arange(0, len(labels))
    family_rows = recovery_adjusted_family_metrics(scores, labels, annotations, roles, idx, alerts=alerts)
    family_b = next(row for row in family_rows if row["anomaly_type"] == "B")
    assert family_b["n_active_recovery_overlap_excluded"] > 0
    assert family_b["negative_definition"] == "stable_clean_only"

    overall = recovery_adjusted_overall_metrics(scores, labels, roles, idx, alerts=alerts)
    assert overall["n_recovery_only_excluded"] > 0
    assert overall["n_active_recovery_overlap_excluded"] > 0
    operating = recovery_aware_operating_rates("m", alerts, roles, idx, split="validation")
    assert {row["temporal_role"] for row in operating} >= {
        ROLE_ACTIVE, ROLE_ACTIVE_DURING_RECOVERY, ROLE_RECOVERY_ONLY, ROLE_STABLE_CLEAN
    }

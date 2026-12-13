from app.research.temporal_protocol import (
    annotate_recovery_windows,
    prepare_benchmark_config,
    temporal_support,
)
from app.research.benchmark_plan import build_benchmark_plan


def templates():
    return [
        {"anomaly_type": "NODE_ACTIVITY_BURST", "severity": "medium", "duration_windows": 1},
        {"anomaly_type": "EDGE_BURST", "severity": "medium", "duration_windows": 1},
        {"anomaly_type": "COORDINATED_GROUP", "severity": "medium", "duration_windows": 1},
        {"anomaly_type": "COMMUNITY_PERTURBATION", "severity": "medium", "duration_windows": 1, "mode": "densify"},
        {"anomaly_type": "TEMPORAL_DRIFT", "severity": "medium", "duration_windows": 2, "ramp_windows": 5, "persist_windows": 2},
        {"anomaly_type": "NETWORK_STRUCTURAL_CHANGE", "severity": "medium", "duration_windows": 1, "mode": "hub"},
    ]


def test_guard_is_derived_from_rolling_and_longest_enabled_sequence():
    cfg = {
        "features": {"rolling_window": 5},
        "models": {
            "dl.sequence": {"enabled": True, "seq_len": 8},
            "gnn.short": {"enabled": True, "seq_len": 6},
            "ml.flat": {"enabled": True},
            "ml.disabled_seq": {"enabled": False, "seq_len": 100},
        },
    }
    result = temporal_support(cfg)
    assert result["max_forward_support_after_injection"] == 12
    assert result["minimum_split_guard_windows"] == 13
    prepared, audit = prepare_benchmark_config(
        {"protocol": {"guard_windows": 5}}, full_config=cfg
    )
    assert prepared["protocol"]["guard_windows"] == 13
    assert audit["status"] == "passed"


def test_v2_randomized_targets_are_feasible_spaced_and_seed_dependent():
    base = {
        "train_fraction": 0.50,
        "validation_fraction": 0.25,
        "tolerance": 2,
        "seed": 42,
        "protocol": {
            "name": "balanced_all_types_temporal_guard_v2",
            "guard_windows": 13,
            "randomize_target_windows": True,
            "anomaly_families": [x["anomaly_type"] for x in templates()],
        },
        "injection_templates": templates(),
    }
    a = {**base, "_seed_override": 1701}
    b = {**base, "_seed_override": 1801}
    first = build_benchmark_plan(a, n_windows=672)
    second = build_benchmark_plan(b, n_windows=672)
    assert first["protocol"] == "balanced_all_types_temporal_guard_v2"
    assert first["guard_windows"] == 13
    assert first["validation_test_seeds_disjoint"] is True
    assert [x["target_window"] for x in first["validation"]] != [x["target_window"] for x in second["validation"]]
    min_sep = first["min_injection_separation_windows"]
    assert min_sep == first["max_effective_duration_windows"] + 2 + 1
    assert first["recovery_overlap_across_injections_possible"] is True
    for part in ("validation", "test"):
        targets = sorted(x["target_window"] for x in first[part])
        assert all(b - a >= min_sep for a, b in zip(targets, targets[1:]))


def test_recovery_annotation_does_not_overwrite_positive_targets():
    annotations = [{"window_id": i, "positive": 1 if 2 <= i <= 4 else 0, "anomaly_types": []} for i in range(20)]
    records = [{"injection_id": "inj1", "anomaly_type": "EDGE_BURST", "end_window": 4}]
    rows = annotate_recovery_windows(annotations, records, tolerance=2, forward_support=8)
    ids = {row["window_id"] for row in rows}
    assert ids == {7, 8, 9, 10, 11, 12}
    assert annotations[5].get("recovery", False) is False
    assert annotations[7]["positive"] == 0
    assert annotations[7]["recovery"] is True


def test_v2_keeps_twenty_window_history_and_guard_28_feasible_for_672_windows():
    base = {
        "train_fraction": 0.50,
        "validation_fraction": 0.25,
        "tolerance": 2,
        "seed": 42,
        "protocol": {
            "name": "balanced_all_types_temporal_guard_v2",
            "guard_windows": 28,
            "randomize_target_windows": True,
            "anomaly_families": [x["anomaly_type"] for x in templates()],
        },
        "injection_templates": templates(),
    }
    first = build_benchmark_plan(base, n_windows=672)
    assert first["guard_windows"] == 28
    assert first["min_injection_separation_windows"] == 10
    for part in ("validation", "test"):
        bounds = first["partition_bounds"][part]
        for item in first[part]:
            assert item["target_window"] >= bounds["start"] + 28
            assert item["target_window"] + item["effective_duration_windows"] - 1 <= bounds["end"] - 28

from __future__ import annotations

from app.research.benchmark_plan import build_benchmark_plan
from app.research.calibration import select_validation_threshold


TEMPLATES = [
    {"anomaly_type": "NODE_ACTIVITY_BURST", "severity": "medium", "duration_windows": 1},
    {"anomaly_type": "EDGE_BURST", "severity": "medium", "duration_windows": 1},
    {"anomaly_type": "COORDINATED_GROUP", "severity": "medium", "duration_windows": 1},
    {"anomaly_type": "COMMUNITY_PERTURBATION", "severity": "medium", "duration_windows": 1, "mode": "densify"},
    {"anomaly_type": "TEMPORAL_DRIFT", "severity": "medium", "duration_windows": 2, "ramp_windows": 5, "persist_windows": 2},
    {"anomaly_type": "NETWORK_STRUCTURAL_CHANGE", "severity": "medium", "duration_windows": 1, "mode": "hub"},
]


def _cfg():
    return {
        "benchmark": {
            "train_fraction": 0.60,
            "validation_fraction": 0.20,
            "tolerance": 2,
            "seed": 42,
            "protocol": {
                "name": "balanced_all_types_v1",
                "primary_seed_namespace": 42,
                "guard_windows": 5,
                "validation_seeds": [101, 201, 301, 401, 501, 601],
                "test_seeds": [1001, 1101, 1201, 1301, 1401, 1501],
                "anomaly_families": [x["anomaly_type"] for x in TEMPLATES],
            },
            "injection_templates": TEMPLATES,
        }
    }


def test_balanced_protocol_has_all_families_in_both_partitions():
    plan = build_benchmark_plan(_cfg(), n_windows=672)
    expected = set(plan["anomaly_families"])
    assert {r["anomaly_type"] for r in plan["validation"]} == expected
    assert {r["anomaly_type"] for r in plan["test"]} == expected
    assert {r["seed"] for r in plan["validation"]}.isdisjoint({r["seed"] for r in plan["test"]})
    for part in ("validation", "test"):
        start = plan["partition_bounds"][part]["start"]
        end = plan["partition_bounds"][part]["end"]
        for rec in plan[part]:
            assert start <= rec["target_window"] <= end


def test_balanced_protocol_scales_to_620_windows():
    plan = build_benchmark_plan(_cfg(), n_windows=620)
    assert plan["partition_bounds"]["train"] == {"start": 0, "end": 371}
    assert plan["partition_bounds"]["validation"] == {"start": 372, "end": 495}
    assert plan["partition_bounds"]["test"] == {"start": 496, "end": 619}
    assert len(plan["validation"]) == 6
    assert len(plan["test"]) == 6


def test_constrained_calibration_does_not_choose_100_percent_far_when_feasible():
    scores = [0.1, 0.2, 0.3, 0.4, 0.45, 0.46, 0.47, 0.48, 0.8, 0.9]
    labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    result = select_validation_threshold(
        scores,
        labels,
        max_false_alarm_rate=0.20,
    )
    assert result.constraint_met is True
    assert result.validation_false_alarm_rate <= 0.20


def test_benchmark_section_direct_config_shape_is_supported():
    benchmark_section = _cfg()["benchmark"]
    plan = build_benchmark_plan(benchmark_section, n_windows=620)
    assert len(plan["validation"]) == 6
    assert len(plan["test"]) == 6
    assert set(r["anomaly_type"] for r in plan["validation"]) == set(benchmark_section["protocol"]["anomaly_families"])


def test_temporal_drift_uses_effective_injector_span():
    plan = build_benchmark_plan(_cfg(), n_windows=620)
    drift = [r for r in plan["test"] if r["anomaly_type"] == "TEMPORAL_DRIFT"][0]
    assert drift["ramp_windows"] == 5
    assert drift["persist_windows"] == 2
    assert drift["effective_duration_windows"] == 7


def test_randomized_target_placement_is_seeded_spaced_and_partition_safe():
    cfg = _cfg()
    cfg["benchmark"]["protocol"]["randomize_target_windows"] = True
    cfg["benchmark"]["_seed_override"] = 1701
    first = build_benchmark_plan(cfg, n_windows=672)
    repeat = build_benchmark_plan(cfg, n_windows=672)
    cfg["benchmark"]["_seed_override"] = 1801
    second_seed = build_benchmark_plan(cfg, n_windows=672)

    assert first["target_placement_mode"] == "seeded_random_within_partition"
    assert first["target_placement_seeds"] == repeat["target_placement_seeds"]
    assert [x["target_window"] for x in first["validation"]] == [x["target_window"] for x in repeat["validation"]]
    assert [x["target_window"] for x in first["validation"]] != [x["target_window"] for x in second_seed["validation"]]
    guard = first["guard_windows"]
    max_duration = max(x["effective_duration_windows"] for x in first["all_injections"])
    for partition in ("validation", "test"):
        rows = first[partition]
        bounds = first["partition_bounds"][partition]
        targets = sorted(x["target_window"] for x in rows)
        assert all(bounds["start"] <= x <= bounds["end"] for x in targets)
        assert all((b-a) >= guard + max_duration for a, b in zip(targets, targets[1:]))
        assert {x["anomaly_type"] for x in rows} == set(first["anomaly_families"])


def test_fixed_target_placement_remains_backward_compatible_by_default():
    cfg = _cfg()
    cfg["benchmark"]["_seed_override"] = 1701
    first = build_benchmark_plan(cfg, n_windows=672)
    cfg["benchmark"]["_seed_override"] = 1801
    second = build_benchmark_plan(cfg, n_windows=672)
    assert first["target_placement_mode"] == "fixed_evenly_spaced"
    assert [x["target_window"] for x in first["validation"]] == [x["target_window"] for x in second["validation"]]


def test_recovery_isolated_protocol_separates_temporal_support_and_rotates_families_across_seeds():
    cfg = _cfg()
    cfg["benchmark"]["train_fraction"] = 0.50
    cfg["benchmark"]["validation_fraction"] = 0.25
    protocol = cfg["benchmark"]["protocol"]
    protocol["name"] = "balanced_recovery_isolated_family_v3"
    protocol["guard_windows"] = 28
    protocol["randomize_target_windows"] = True
    protocol["families_per_partition"] = 3
    protocol["temporal_support"] = {
        "rolling_window": 20,
        "max_enabled_sequence_length": 8,
        "max_forward_support_after_injection": 27,
        "minimum_split_guard_windows": 28,
    }
    suite = []
    for seed in (1701, 1801, 1901):
        cfg["benchmark"]["_seed_override"] = seed
        suite.append(build_benchmark_plan(cfg, n_windows=672))

    for plan in suite:
        assert plan["family_coverage_scope"] == "aggregated_across_suite_seeds"
        assert len(plan["validation_families"]) == 3
        assert len(plan["test_families"]) == 3
        assert plan["recovery_overlap_across_injections_possible"] is False
        for partition in ("validation", "test"):
            rows = sorted(plan[partition], key=lambda row: row["target_window"])
            assert len(rows) == 3
            required_separation = plan["min_injection_separation_windows_by_partition"][partition]
            assert all(
                b["target_window"] - a["target_window"] >= required_separation
                for a, b in zip(rows, rows[1:])
            )

    expected = set(suite[0]["anomaly_families"])
    assert set.union(*[
        {row["anomaly_type"] for row in plan["validation"]} for plan in suite
    ]) == expected
    assert set.union(*[
        {row["anomaly_type"] for row in plan["test"]} for plan in suite
    ]) == expected

    # Verify the planned episode/support windows, not just target-start gaps.
    from app.research.temporal_protocol import annotate_recovery_windows
    from app.research.recovery_aware_evaluation import build_temporal_window_roles
    plan = suite[0]
    annotations = [
        {"window_id": i, "positive": 0, "anomaly_types": [], "injection_ids": [], "partitions": []}
        for i in range(plan["n_windows"])
    ]
    records = []
    for row in plan["all_injections"]:
        rec = {
            **row,
            "injection_id": f"{row['partition']}:{row['anomaly_type']}:{row['seed']}",
            "start_window": int(row["target_window"]),
            "end_window": int(row["target_window"]) + int(row["effective_duration_windows"]) - 1,
        }
        records.append(rec)
        lo = max(0, rec["start_window"] - 2)
        hi = min(plan["n_windows"] - 1, rec["end_window"] + 2)
        for wid in range(lo, hi + 1):
            annotations[wid]["positive"] = 1
            annotations[wid]["anomaly_types"].append(rec["anomaly_type"])
            annotations[wid]["injection_ids"].append(rec["injection_id"])
            annotations[wid]["partitions"].append(rec["partition"])
    annotate_recovery_windows(annotations, records, tolerance=2, forward_support=27)
    _, overlaps, role_audit = build_temporal_window_roles(
        annotations, records, tolerance=2, forward_support=27,
    )
    assert overlaps.empty
    assert role_audit["active_recovery_overlap_windows_n"] == 0
    assert role_audit["recovery_annotation_mismatches_n"] == 0

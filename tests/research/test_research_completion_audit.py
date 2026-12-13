import json
from pathlib import Path

from audit_research_completion import EXPECTED_FAMILIES, audit_run


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_completion_audit_distinguishes_passed_invariants_from_pending_research(tmp_path):
    _write(tmp_path / "execution_contract.json", {
        "overall_status": "incomplete",
        "benchmark": {"enabled": True},
        "models": {
            "ml.isolation_forest": {
                "enabled": True, "status": "complete", "score_artifact_exists": True,
            }
        },
        "phases": {
            "risk_learning": {"enabled": True, "status": "skipped", "reason": "risk labels not supplied"},
            "generalization": {"enabled": True, "status": "pending_data", "reason": "second dataset not supplied"},
        },
    })
    _write(tmp_path / "integrity/frozen_baseline_integrity.json", {
        "status": "passed", "verified_hashes": 61, "expected_hashes": 61, "mismatches": [],
    })
    _write(tmp_path / "evaluation/temporal_protocol_audit.json", {"minimum_split_guard_windows": 28})

    validation = []
    test = []
    for i, family in enumerate(sorted(EXPECTED_FAMILIES)):
        validation.append({"anomaly_type": family, "target_window": 365 + i * 13, "effective_duration_windows": 1})
        test.append({"anomaly_type": family, "target_window": 533 + i * 13, "effective_duration_windows": 1})
    _write(tmp_path / "benchmark/plan.json", {
        "protocol": "balanced_all_types_temporal_guard_v2",
        "guard_windows": 28,
        "partition_bounds": {
            "validation": {"start": 336, "end": 503},
            "test": {"start": 504, "end": 671},
        },
        "validation": validation,
        "test": test,
        "validation_test_seeds_disjoint": True,
        "target_placement_mode": "seeded_random_within_partition",
    })

    report = audit_run(tmp_path)
    assert report["status"] == "execution_checks_passed_with_pending_work"
    assert report["checks"]["frozen_baseline"]["status"] == "passed"
    assert report["checks"]["benchmark_protocol"]["status"] == "passed"
    assert {p["phase"] for p in report["pending_phases"]} == {"risk_learning", "generalization"}
    assert report["policy_selection"] == "not_selected_by_audit"

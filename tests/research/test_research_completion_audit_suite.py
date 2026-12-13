import json
from pathlib import Path

from audit_research_completion import audit_run


def write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def make_seed(root: Path, run_id: str):
    seed = root / run_id
    write(seed / "execution_contract.json", {
        "overall_status": "complete",
        "benchmark": {"enabled": False},
        "models": {
            "ml.isolation_forest": {
                "enabled": True,
                "status": "complete",
                "score_artifact_exists": True,
            }
        },
        "phases": {},
    })
    write(seed / "integrity/frozen_baseline_integrity.json", {
        "status": "passed", "verified_hashes": 61,
        "expected_hashes": 61, "mismatches": [],
    })
    write(seed / "summary.json", {"status": "complete", "benchmark": {"effective": False}})
    return seed


def test_audits_suite_members_instead_of_looking_for_contract_at_suite_root(tmp_path):
    make_seed(tmp_path, "seed_1701")
    make_seed(tmp_path, "seed_1801")
    write(tmp_path / "suite_summary.json", {
        "suite_id": tmp_path.name,
        "seeds": [1701, 1801],
        "n_requested": 2,
        "n_success": 2,
        "members": [
            {"seed": 1701, "run_id": "seed_1701", "status": "complete", "frozen_baseline_integrity": {"status": "passed"}},
            {"seed": 1801, "run_id": "seed_1801", "status": "complete", "frozen_baseline_integrity": {"status": "passed"}},
        ],
        "all_frozen_baseline_integrity_passed": True,
    })

    report = audit_run(tmp_path)
    assert report["run_type"] == "multi_seed_suite"
    assert report["status"] == "execution_complete_scientific_review_still_required"
    assert report["suite"]["audited_member_runs_n"] == 2
    assert all(not member["failures"] for member in report["member_runs"])


def test_empty_model_inventory_is_not_a_vacuous_pass(tmp_path):
    run = tmp_path / "one_run"
    write(run / "execution_contract.json", {
        "overall_status": "complete", "benchmark": {"enabled": False},
        "models": {}, "phases": {},
    })
    write(run / "integrity/frozen_baseline_integrity.json", {
        "status": "passed", "verified_hashes": 61,
        "expected_hashes": 61, "mismatches": [],
    })
    write(run / "summary.json", {"status": "complete", "benchmark": {"effective": False}})

    report = audit_run(run)
    assert report["status"] == "failed_invariants"
    assert "model_inventory_missing_or_empty" in report["failures"]
    assert report["checks"]["learned_models"]["status"] == "missing_inventory"


def test_isolated_episode_family_coverage_is_aggregated_across_suite_seeds(tmp_path):
    from audit_research_completion import EXPECTED_FAMILIES

    families = sorted(EXPECTED_FAMILIES)
    selected = [
        (families[0:3], families[3:6]),
        ([families[2], families[3], families[4]], [families[0], families[1], families[2]]),
        ([families[4], families[5], families[0]], [families[3], families[4], families[5]]),
    ]
    members = []
    for i, (val_families, test_families) in enumerate(selected):
        run_id = f"seed_{1701 + 100 * i}"
        seed = make_seed(tmp_path, run_id)
        # Swap the generic clean run for a v3 benchmark run.
        write(seed / "execution_contract.json", {
            "overall_status": "complete",
            "benchmark": {"enabled": True},
            "models": {
                "ml.isolation_forest": {
                    "enabled": True, "status": "complete", "score_artifact_exists": True,
                }
            },
            "phases": {},
        })
        write(seed / "evaluation/temporal_protocol_audit.json", {
            "minimum_split_guard_windows": 28,
            "max_forward_support_after_injection": 27,
        })
        val_rows = [
            {"anomaly_type": family, "target_window": 364 + j * 37, "effective_duration_windows": 7}
            for j, family in enumerate(val_families)
        ]
        test_rows = [
            {"anomaly_type": family, "target_window": 532 + j * 37, "effective_duration_windows": 7}
            for j, family in enumerate(test_families)
        ]
        write(seed / "benchmark/plan.json", {
            "protocol": "balanced_recovery_isolated_family_v3",
            "family_coverage_scope": "aggregated_across_suite_seeds",
            "families_per_partition": 3,
            "anomaly_families": families,
            "guard_windows": 28,
            "tolerance_windows": 2,
            "max_forward_support_after_injection_windows": 27,
            "partition_bounds": {
                "validation": {"start": 336, "end": 503},
                "test": {"start": 504, "end": 671},
            },
            "validation": val_rows,
            "test": test_rows,
            "validation_test_seeds_disjoint": True,
            "target_placement_mode": "seeded_random_within_partition",
        })
        members.append({"run_id": run_id, "seed": 1701 + 100 * i, "status": "complete"})

    write(tmp_path / "suite_summary.json", {
        "suite_id": tmp_path.name,
        "n_requested": 3,
        "n_success": 3,
        "members": members,
        "all_frozen_baseline_integrity_passed": True,
    })
    report = audit_run(tmp_path)
    assert report["status"] != "failed_invariants"
    assert report["suite"]["family_coverage"]["status"] == "passed"
    assert set(report["suite"]["family_coverage"]["validation_families"]) == EXPECTED_FAMILIES
    assert set(report["suite"]["family_coverage"]["test_families"]) == EXPECTED_FAMILIES

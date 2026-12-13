#!/usr/bin/env python3
"""Audit a single research run or a multi-seed research suite.

The audit checks recorded execution invariants and artifacts. It never selects
models, fusion weights, policies, or mitigation actions, and it cannot establish
scientific validity from artifact presence alone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

EXPECTED_FAMILIES = {
    "NODE_ACTIVITY_BURST",
    "EDGE_BURST",
    "COORDINATED_GROUP",
    "COMMUNITY_PERTURBATION",
    "TEMPORAL_DRIFT",
    "NETWORK_STRUCTURAL_CHANGE",
}


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _audit_single_run(root: Path) -> dict[str, Any]:
    contract = _load_json(root / "execution_contract.json")
    summary = _load_json(root / "summary.json")
    integrity = _load_json(root / "integrity" / "frozen_baseline_integrity.json")
    plan = _load_json(root / "benchmark" / "plan.json")
    temporal = _load_json(root / "evaluation" / "temporal_protocol_audit.json")

    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    pending: list[dict[str, str]] = []

    if not isinstance(contract, dict):
        checks["execution_contract"] = {"status": "missing", "path": "execution_contract.json"}
        failures.append("execution_contract_missing_or_invalid")
    else:
        checks["execution_contract"] = {
            "status": "present",
            "overall_status": contract.get("overall_status"),
        }

    if isinstance(integrity, dict):
        mismatches = integrity.get("mismatches", [])
        passed = (
            integrity.get("status") == "passed"
            and isinstance(integrity.get("verified_hashes"), int)
            and integrity.get("verified_hashes") == integrity.get("expected_hashes")
            and not mismatches
        )
        checks["frozen_baseline"] = {
            "status": "passed" if passed else "failed",
            "verified_hashes": integrity.get("verified_hashes"),
            "expected_hashes": integrity.get("expected_hashes"),
            "mismatches_n": len(mismatches) if isinstance(mismatches, list) else None,
        }
        if not passed:
            failures.append("frozen_baseline_integrity_failed")
    else:
        checks["frozen_baseline"] = {"status": "missing_or_invalid"}
        failures.append("frozen_baseline_integrity_missing")

    benchmark_cfg = contract.get("benchmark", {}) if isinstance(contract, dict) else {}
    benchmark_enabled = bool(benchmark_cfg.get("enabled", False))
    if not benchmark_enabled and isinstance(summary, dict):
        benchmark_enabled = bool((summary.get("benchmark") or {}).get("effective", False))

    if benchmark_enabled:
        if not isinstance(plan, dict):
            checks["benchmark_protocol"] = {"status": "missing_plan"}
            failures.append("benchmark_plan_missing")
        else:
            validation_rows = plan.get("validation", [])
            test_rows = plan.get("test", [])
            fam_v = {str(row.get("anomaly_type")) for row in validation_rows if isinstance(row, dict)}
            fam_t = {str(row.get("anomaly_type")) for row in test_rows if isinstance(row, dict)}
            bounds = plan.get("partition_bounds", {}) or {}
            guard = int(plan.get("guard_windows", 0) or 0)
            temporal_support = (temporal or {}).get("temporal_support", {}) if isinstance(temporal, dict) else {}
            plan_support = plan.get("temporal_support", {}) or {}
            temporal_min = int(
                ((temporal or {}).get("minimum_split_guard_windows", 0)
                 or temporal_support.get("minimum_split_guard_windows", 0)
                 or plan_support.get("minimum_split_guard_windows", 0))
                if isinstance(temporal, dict) else plan_support.get("minimum_split_guard_windows", 0)
            )
            protocol_name = str(plan.get("protocol", ""))
            family_scope = str(plan.get("family_coverage_scope", "per_run"))
            if family_scope == "aggregated_across_suite_seeds" or protocol_name == "balanced_recovery_isolated_family_v3":
                required_per_partition = int(plan.get("families_per_partition", 0) or 0)
                family_complete = (
                    required_per_partition > 0
                    and len(fam_v) == required_per_partition
                    and len(fam_t) == required_per_partition
                    and fam_v.issubset(EXPECTED_FAMILIES)
                    and fam_t.issubset(EXPECTED_FAMILIES)
                )
            else:
                required_per_partition = len(EXPECTED_FAMILIES)
                family_complete = fam_v == EXPECTED_FAMILIES and fam_t == EXPECTED_FAMILIES
            guard_ok = guard >= temporal_min
            placements_ok = True
            placement_errors: list[dict[str, Any]] = []
            for partition in ("validation", "test"):
                bound = bounds.get(partition, {}) or {}
                lo, hi = int(bound.get("start", -1)), int(bound.get("end", -1))
                rows = plan.get(partition, []) or []
                for item in rows:
                    if not isinstance(item, dict):
                        placements_ok = False
                        placement_errors.append({"partition": partition, "error": "invalid_plan_row"})
                        continue
                    target = int(item.get("target_window", -1))
                    duration = int(item.get("effective_duration_windows", item.get("duration_windows", 1)))
                    if lo < 0 or hi < lo or target < lo + guard or target + duration - 1 > hi - guard:
                        placements_ok = False
                        placement_errors.append({"partition": partition, "target_window": target})
            recovery_spacing_ok = True
            recovery_spacing_errors: list[dict[str, Any]] = []
            if protocol_name == "balanced_recovery_isolated_family_v3":
                tolerance = int(plan.get("tolerance_windows", 2))
                forward_support = int(
                    (temporal or {}).get("max_forward_support_after_injection", 0)
                    if isinstance(temporal, dict)
                    else plan.get("max_forward_support_after_injection_windows", 0)
                )
                for partition in ("validation", "test"):
                    rows = sorted(plan.get(partition, []) or [], key=lambda row: int(row.get("target_window", -1)))
                    for left, right in zip(rows, rows[1:]):
                        left_end = int(left.get("target_window", -1)) + int(left.get("effective_duration_windows", left.get("duration_windows", 1))) - 1
                        required_gap = int(left_end + forward_support + tolerance + 1 - int(left.get("target_window", -1)))
                        actual_gap = int(right.get("target_window", -1)) - int(left.get("target_window", -1))
                        if actual_gap < required_gap:
                            recovery_spacing_ok = False
                            recovery_spacing_errors.append({"partition": partition, "left_target": left.get("target_window"), "right_target": right.get("target_window"), "actual_gap": actual_gap, "required_gap": required_gap})
            benchmark_pass = family_complete and guard_ok and placements_ok and recovery_spacing_ok
            checks["benchmark_protocol"] = {
                "status": "passed" if benchmark_pass else "failed",
                "protocol": plan.get("protocol"),
                "guard_windows": guard,
                "required_guard_windows": temporal_min,
                "all_six_families_in_validation_and_test": (fam_v == EXPECTED_FAMILIES and fam_t == EXPECTED_FAMILIES),
                "families_satisfy_per_run_protocol": family_complete,
                "required_families_per_partition": required_per_partition,
                "family_coverage_scope": family_scope,
                "validation_families": sorted(fam_v),
                "test_families": sorted(fam_t),
                "target_placements_respect_split_guard": placements_ok,
                "recovery_spacing_ok": recovery_spacing_ok,
                "recovery_spacing_errors": recovery_spacing_errors[:20],
                "placement_errors": placement_errors[:20],
                "validation_test_seeds_disjoint": plan.get("validation_test_seeds_disjoint"),
                "target_placement_mode": plan.get("target_placement_mode"),
                "recovery_overlap_across_injections_possible": plan.get("recovery_overlap_across_injections_possible"),
            }
            if not benchmark_pass:
                failures.append("benchmark_protocol_invariant_failed")
    else:
        checks["benchmark_protocol"] = {"status": "not_requested"}

    model_report = contract.get("models", {}) if isinstance(contract, dict) else {}
    if not isinstance(model_report, dict) or not model_report:
        checks["learned_models"] = {
            "status": "missing_inventory",
            "enabled_models_n": 0,
            "complete_models_n": 0,
            "incomplete_models": [],
        }
        failures.append("model_inventory_missing_or_empty")
    else:
        incomplete_models = []
        enabled_models = [m for m in model_report.values() if isinstance(m, dict) and bool(m.get("enabled"))]
        for name, model in model_report.items():
            if not isinstance(model, dict):
                incomplete_models.append(name)
            elif model.get("enabled") and (
                model.get("status") != "complete" or not model.get("score_artifact_exists")
            ):
                incomplete_models.append(name)
        complete_n = sum(
            1 for m in enabled_models
            if m.get("status") == "complete" and bool(m.get("score_artifact_exists"))
        )
        model_pass = not incomplete_models
        checks["learned_models"] = {
            "status": "passed" if model_pass else "failed",
            "enabled_models_n": len(enabled_models),
            "complete_models_n": complete_n,
            "configured_model_inventory_n": len(model_report),
            "incomplete_models": incomplete_models,
        }
        if not model_pass:
            failures.append("enabled_model_missing_complete_score_artifact")

    phase_report = contract.get("phases", {}) if isinstance(contract, dict) else {}
    if isinstance(phase_report, dict):
        for name, phase in phase_report.items():
            if isinstance(phase, dict) and phase.get("enabled") and phase.get("status") != "complete":
                pending.append({
                    "phase": str(name),
                    "status": str(phase.get("status")),
                    "reason": str(phase.get("reason") or ""),
                })

    parity = _load_json(root / "evaluation" / "representation_parity.json")
    if isinstance(parity, dict) and str(parity.get("status", "")).startswith("awaiting"):
        if not any(item["phase"] == "representation_parity" for item in pending):
            pending.append({
                "phase": "representation_parity",
                "status": str(parity.get("status")),
                "reason": str(parity.get("reason", "")),
            })

    if failures:
        status = "failed_invariants"
    elif pending or (isinstance(contract, dict) and contract.get("overall_status") != "complete"):
        status = "execution_checks_passed_with_pending_work"
    else:
        status = "execution_complete_scientific_review_still_required"

    return {
        "schema_version": "research_completion_audit_v2",
        "run_dir": str(root),
        "run_type": "single_run",
        "status": status,
        "checks": checks,
        "failures": failures,
        "pending_phases": pending,
        "policy_selection": "not_selected_by_audit",
        "scientific_claim_guard": "artifact and execution checks do not prove generalization, causal mitigation benefit, or model superiority",
    }


def _suite_member_dirs(root: Path, suite_summary: dict[str, Any] | None) -> list[tuple[str, Path]]:
    members: list[tuple[str, Path]] = []
    if isinstance(suite_summary, dict) and isinstance(suite_summary.get("members"), list):
        for member in suite_summary["members"]:
            if not isinstance(member, dict):
                continue
            run_id = str(member.get("run_id", "")).strip()
            if run_id:
                members.append((run_id, root / run_id))
    if not members:
        for child in sorted(root.glob("seed_*")):
            if child.is_dir() and (
                (child / "execution_contract.json").is_file()
                or (child / "summary.json").is_file()
            ):
                members.append((child.name, child))
    return members


def _audit_suite(root: Path) -> dict[str, Any]:
    suite_summary = _load_json(root / "suite_summary.json")
    suite_doc = suite_summary if isinstance(suite_summary, dict) else None
    member_dirs = _suite_member_dirs(root, suite_doc)
    failures: list[str] = []
    reports: list[dict[str, Any]] = []

    if not member_dirs:
        failures.append("suite_member_runs_not_found")
    for run_id, run_dir in member_dirs:
        if not run_dir.is_dir():
            failures.append(f"suite_member_missing:{run_id}")
            reports.append({"run_id": run_id, "run_dir": str(run_dir), "status": "missing_run_directory"})
            continue
        result = _audit_single_run(run_dir)
        reports.append({
            "run_id": run_id,
            "run_dir": str(run_dir),
            "status": result["status"],
            "failures": result["failures"],
            "pending_phases": result["pending_phases"],
            "checks": result["checks"],
        })
        failures.extend(f"{run_id}:{failure}" for failure in result["failures"])

    v3_member_reports = [
        row for row in reports
        if (row.get("checks", {}).get("benchmark_protocol", {}) or {}).get("family_coverage_scope") == "aggregated_across_suite_seeds"
    ]
    suite_family_coverage = {"status": "not_required", "validation_families": [], "test_families": [], "missing_validation_families": [], "missing_test_families": []}
    if v3_member_reports:
        val_union = set()
        test_union = set()
        for row in v3_member_reports:
            protocol_check = row.get("checks", {}).get("benchmark_protocol", {}) or {}
            val_union.update(map(str, protocol_check.get("validation_families", [])))
            test_union.update(map(str, protocol_check.get("test_families", [])))
        missing_val = sorted(EXPECTED_FAMILIES - val_union)
        missing_test = sorted(EXPECTED_FAMILIES - test_union)
        family_pass = not missing_val and not missing_test
        suite_family_coverage = {
            "status": "passed" if family_pass else "failed",
            "coverage_scope": "aggregated_across_suite_seeds",
            "validation_families": sorted(val_union),
            "test_families": sorted(test_union),
            "missing_validation_families": missing_val,
            "missing_test_families": missing_test,
        }
        if not family_pass:
            failures.append("isolated_episode_suite_family_coverage_incomplete")

    requested = None
    successful = None
    suite_preflight = None
    if isinstance(suite_doc, dict):
        requested = suite_doc.get("n_requested")
        successful = suite_doc.get("n_success")
        suite_preflight = suite_doc.get("decision_sensitivity_protocol_preflight")
        if isinstance(requested, int) and requested != len(member_dirs):
            failures.append("suite_member_count_does_not_match_requested_seeds")
        if isinstance(successful, int) and requested is not None and successful != requested:
            failures.append("suite_did_not_complete_all_requested_seeds")
        if suite_doc.get("all_frozen_baseline_integrity_passed") is False:
            failures.append("suite_summary_reports_frozen_baseline_failure")
    else:
        failures.append("suite_summary_missing_or_invalid")

    pending_members = [m["run_id"] for m in reports if m.get("pending_phases")]
    nonterminal_members = [
        m["run_id"] for m in reports
        if m.get("status") == "execution_checks_passed_with_pending_work"
    ]
    if failures:
        status = "failed_invariants"
    elif pending_members or nonterminal_members:
        status = "execution_checks_passed_with_pending_work"
    else:
        status = "execution_complete_scientific_review_still_required"

    return {
        "schema_version": "research_completion_audit_v2",
        "run_dir": str(root),
        "run_type": "multi_seed_suite",
        "status": status,
        "suite": {
            "suite_id": suite_doc.get("suite_id") if suite_doc else root.name,
            "requested_seeds_n": requested,
            "successful_seeds_n": successful,
            "audited_member_runs_n": len(member_dirs),
            "decision_sensitivity_protocol_preflight": suite_preflight,
            "all_frozen_baseline_integrity_passed": suite_doc.get("all_frozen_baseline_integrity_passed") if suite_doc else None,
            "family_coverage": suite_family_coverage,
        },
        "member_runs": reports,
        "failures": failures,
        "members_with_pending_phases": pending_members,
        "policy_selection": "not_selected_by_audit",
        "scientific_claim_guard": "artifact and execution checks do not prove generalization, causal mitigation benefit, or model superiority",
    }


def audit_run(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    suite_summary = _load_json(root / "suite_summary.json")
    has_suite_members = bool(_suite_member_dirs(root, suite_summary if isinstance(suite_summary, dict) else None))
    if isinstance(suite_summary, dict) or (has_suite_members and not (root / "execution_contract.json").is_file()):
        return _audit_suite(root)
    return _audit_single_run(root)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Path to research_runs/<run-id> or research_runs/suite_<id>")
    args = parser.parse_args()
    root = Path(args.run_dir)
    report = audit_run(root)
    output = root / "research_completion_audit.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nSaved audit: {output}")
    return 1 if report["status"] == "failed_invariants" else 0


if __name__ == "__main__":
    raise SystemExit(main())

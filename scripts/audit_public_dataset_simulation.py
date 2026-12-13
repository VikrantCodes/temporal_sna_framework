#!/usr/bin/env python3
"""Read-only readiness audit for public-dataset accelerated replay experiment artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PHASES = {
    "ai_twin": Path("twin/twin_surrogate.json"),
    "mitigation_research": Path("mitigation/mitigation_research.json"),
    "risk_learning": Path("risk_learning/risk_learning.json"),
    "agentic": Path("agentic/agentic_summary.json"),
    "mitigation_comparison": Path("mitigation_comparison/mitigation_comparison.json"),
    "generalization": Path("generalization/generalization_audit.json"),
    "representation_parity": Path("evaluation/representation_parity.json"),
}


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError, UnicodeError):
        return None


def phase_classification(payload: dict[str, Any] | None) -> tuple[str, str]:
    if payload is None:
        return "MISSING_ARTIFACT", "expected phase artifact is missing or invalid"
    status = str(payload.get("status", "not_reported")).lower()
    if status in {"failed", "error", "schema_error"}:
        return "FAIL", str(payload.get("error") or payload.get("reason") or status)
    if status.startswith("pending") or status.startswith("awaiting") or status in {
        "schema_ready_not_evaluated", "not_evaluated", "skipped_missing_inputs"
    }:
        return "BLOCKED_DATA", str(payload.get("reason") or payload.get("evaluation_status") or status)
    if status == "disabled" or payload.get("enabled") is False:
        return "DISABLED", str(payload.get("reason") or "module intentionally disabled")
    if status in {"complete", "passed", "cross_dataset_evaluation_complete"}:
        return "EXECUTION_COMPLETE_REVIEW_REQUIRED", "execution completed; inspect metrics and protocol before claiming scientific validity"
    return "REVIEW", str(payload.get("reason") or status)


def audit_suite(suite_root: Path) -> dict[str, Any]:
    suite_summary = read_json(suite_root / "suite_summary.json")
    manifest = read_json(suite_root / "public_dataset_run_manifest.json")
    issues: list[str] = []
    if suite_summary is None:
        issues.append("suite_summary.json missing/invalid")
    if manifest is None:
        issues.append("public_dataset_run_manifest.json missing/invalid")
    if manifest and manifest.get("social_platform_apis_used") is not False:
        issues.append("manifest does not explicitly confirm social-platform APIs were not used")
    if manifest and manifest.get("paid_data_api_used") is not False:
        issues.append("manifest does not explicitly confirm paid data APIs were not used")

    members = suite_summary.get("members", []) if suite_summary else []
    seed_reports: list[dict[str, Any]] = []
    overall_failed = bool(issues)
    any_blocked = False
    for member in members if isinstance(members, list) else []:
        if not isinstance(member, dict):
            continue
        run_id = str(member.get("run_id", ""))
        run_dir = suite_root / run_id
        summary = read_json(run_dir / "summary.json")
        seed_issues: list[str] = []
        if summary is None:
            seed_issues.append("per-seed summary.json missing/invalid")
            overall_failed = True
        contract = (summary or {}).get("execution_contract", {})
        contract_status = contract.get("overall_status") if isinstance(contract, dict) else None
        if member.get("status") != "complete":
            seed_issues.append(f"seed execution status={member.get('status')}")
            overall_failed = True
        phases: dict[str, Any] = {}
        for phase_name, relative in PHASES.items():
            payload = read_json(run_dir / relative)
            classification, reason = phase_classification(payload)
            phases[phase_name] = {"classification": classification, "status": (payload or {}).get("status"), "reason": reason, "artifact": str(run_dir / relative)}
            if classification in {"BLOCKED_DATA", "DISABLED", "MISSING_ARTIFACT", "REVIEW"}:
                any_blocked = True
            if classification == "FAIL":
                overall_failed = True
        seed_reports.append({
            "run_id": run_id,
            "run_dir": str(run_dir),
            "member_status": member.get("status"),
            "execution_contract_status": contract_status,
            "frozen_baseline_integrity": (member.get("frozen_baseline_integrity") or {}).get("status") if isinstance(member.get("frozen_baseline_integrity"), dict) else None,
            "issues": seed_issues,
            "phases": phases,
        })

    external_audits: dict[str, Any] = {}
    controlled_transfer_path = suite_root / "controlled_synthetic_cross_dataset_generalization.json"
    if not controlled_transfer_path.is_file():
        controlled_transfer_path = suite_root / "controlled_synthetic_cross_dataset_generalization_status.json"
    controlled_transfer = read_json(controlled_transfer_path)
    if controlled_transfer is not None:
        transfer_status = str(controlled_transfer.get("status", "not_reported"))
        external_audits["controlled_synthetic_cross_dataset_generalization"] = {
            "artifact": str(controlled_transfer_path),
            "status": transfer_status,
            "classification": (
                "EXECUTION_COMPLETE_REVIEW_REQUIRED" if transfer_status == "COMPLETE_REVIEW_REQUIRED"
                else "FAIL" if transfer_status in {"FAIL", "PARTIAL_FAILURE"}
                else "BLOCKED_DATA"
            ),
            "label_provenance": controlled_transfer.get("label_provenance"),
            "target_metric_mean_std_across_seeds": controlled_transfer.get("target_metric_mean_std_across_seeds"),
            "source_threshold_tuning_used_target_data": controlled_transfer.get("source_threshold_tuning_used_target_data"),
        }
        if transfer_status in {"FAIL", "PARTIAL_FAILURE"}:
            overall_failed = True
        elif transfer_status != "COMPLETE_REVIEW_REQUIRED":
            any_blocked = True

    parity_path = suite_root.parent / "representation_parity" / "parity_report.json"
    parity = read_json(parity_path)
    if parity is not None:
        external_audits["public_representation_parity"] = {
            "artifact": str(parity_path),
            "status": parity.get("status"),
            "classification": "EXECUTION_COMPLETE_REVIEW_REQUIRED" if parity.get("parity_passed") else "FAIL",
            "parity_passed": parity.get("parity_passed"),
            "matched_window_count": parity.get("matched_window_count"),
            "feature_count": parity.get("feature_count"),
            "dataset_sha256": parity.get("dataset_sha256"),
        }
        if parity.get("parity_passed") is not True:
            overall_failed = True

    telemetry_path = suite_root / "public_replay_telemetry.json"
    telemetry = read_json(telemetry_path)
    if telemetry is None:
        issues.append("public_replay_telemetry.json missing/invalid")
        overall_failed = True
    elif not isinstance(telemetry.get("telemetry_records"), list) or not telemetry.get("telemetry_records"):
        issues.append("no replay telemetry records recorded")
        overall_failed = True

    if not seed_reports:
        issues.append("no per-seed suite members found")
        overall_failed = True
    if overall_failed:
        status = "FAIL"
    elif any_blocked:
        status = "PARTIAL_BLOCKED_OR_DISABLED"
    else:
        status = "EXECUTION_COMPLETE_REVIEW_REQUIRED"

    return {
        "schema_version": "public_dataset_realtime_audit_v1",
        "suite_root": str(suite_root.resolve()),
        "status": status,
        "execution_complete": bool(suite_summary and suite_summary.get("n_success") == suite_summary.get("n_requested")),
        "seed_count": len(seed_reports),
        "dataset": (manifest or {}).get("dataset"),
        "replay_mode": (manifest or {}).get("replay_mode"),
        "wall_clock_speedup": (manifest or {}).get("wall_clock_speedup"),
        "social_platform_apis_used": (manifest or {}).get("social_platform_apis_used"),
        "paid_data_api_used": (manifest or {}).get("paid_data_api_used"),
        "label_provenance": (manifest or {}).get("labels"),
        "issues": issues,
        "seeds": seed_reports,
        "external_audits": external_audits,
        "telemetry": telemetry,
        "scientific_nonclaims": [
            "A completed research phase is execution evidence, not proof of model validity.",
            "The public CollegeMsg source does not itself supply anomaly ground truth in this experiment; positive labels come from controlled synthetic injection.",
            "Independent risk/impact labels are required for a learned-risk claim.",
            "A generalization claim requires a separate target dataset, aligned labels and the same fitted source model.",
            "A Twin claim requires held-out forecast skill plus error analysis; a successful training run alone is insufficient.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", required=True, help="Path printed by run_public_dataset_realtime_simulation.py")
    parser.add_argument("--output-json", default=None, help="Output JSON path; defaults inside the suite")
    args = parser.parse_args()
    suite_root = Path(args.suite_root).expanduser().resolve()
    if not suite_root.is_dir():
        parser.error(f"suite directory does not exist: {suite_root}")
    report = audit_suite(suite_root)
    output = Path(args.output_json).expanduser().resolve() if args.output_json else suite_root / "public_dataset_realtime_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print("PUBLIC DATASET REALTIME AUDIT:", report["status"])
    print("Execution complete:", report["execution_complete"], "| seed count:", report["seed_count"])
    for seed in report["seeds"]:
        print(f"  {seed['run_id']}: member={seed['member_status']} contract={seed['execution_contract_status']}")
        for phase, result in seed["phases"].items():
            print(f"    {phase}: {result['classification']} ({result['status']})")
    for issue in report["issues"]:
        print("ISSUE:", issue)
    print("Report:", output)
    return 2 if report["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())

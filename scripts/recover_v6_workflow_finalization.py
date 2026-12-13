#!/usr/bin/env python3
"""Inventory artifacts from a v1.4 workflow that crashed during final reporting.

This tool is intentionally conservative: it does not reconstruct or fabricate the
canonical V6_DEVELOPMENT_COMPLETION_REPORT.json. It writes a separate report that
lists existing artifacts and evidence-derived statuses, leaving scientific review
and the final authoritative workflow report distinct.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_BASELINE_COUNT = 61


def read_json(path: Path) -> dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {"_payload_type": type(obj).__name__}
    except Exception as exc:
        return {"_read_error": f"{type(exc).__name__}: {exc}"}


def csv_info(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "rows": 0}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = sum(1 for _ in reader)
            columns = reader.fieldnames or []
        return {"exists": True, "rows": rows, "columns": columns, "bytes": path.stat().st_size}
    except Exception as exc:
        return {"exists": True, "rows": None, "error": f"{type(exc).__name__}: {exc}", "bytes": path.stat().st_size}


def verify_current_baseline(project_root: Path) -> dict[str, Any]:
    manifest_path = project_root / "experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json"
    if not manifest_path.is_file():
        return {"status": "blocked_missing_manifest", "manifest": str(manifest_path), "expected_hashes": EXPECTED_BASELINE_COUNT, "verified_hashes": 0, "mismatches": []}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        hashes = manifest.get("hashes_sha256")
    except Exception as exc:
        return {"status": "blocked_unreadable_manifest", "error": f"{type(exc).__name__}: {exc}", "verified_hashes": 0, "mismatches": []}
    if not isinstance(hashes, dict) or len(hashes) != EXPECTED_BASELINE_COUNT:
        return {"status": "blocked_unexpected_manifest_shape", "expected_hashes": EXPECTED_BASELINE_COUNT, "observed_hashes": len(hashes) if isinstance(hashes, dict) else None, "verified_hashes": 0, "mismatches": []}
    mismatches = []
    for raw_rel, expected in hashes.items():
        rel = Path(str(raw_rel).replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts:
            mismatches.append({"path": str(raw_rel), "reason": "unsafe_manifest_path"})
            continue
        path = project_root / rel
        actual = None
        if path.is_file():
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(chunk)
            actual = h.hexdigest()
        if actual != str(expected).lower():
            mismatches.append({"path": str(raw_rel), "expected": str(expected), "actual": actual})
    return {"status": "passed" if not mismatches else "failed", "manifest": str(manifest_path), "expected_hashes": len(hashes), "verified_hashes": len(hashes) - len(mismatches), "mismatches": mismatches}


def _condition_audit(root: Path, mode: str) -> dict[str, Any]:
    path = root / "audits" / f"injection_integrity_{mode}.json"
    audit = read_json(path) if path.is_file() else {}
    families = audit.get("families_observed", []) if isinstance(audit.get("families_observed"), list) else []
    return {
        "artifact": str(path), "exists": path.is_file(), "status": audit.get("status", "missing"),
        "families_observed": sorted(set(str(x).upper() for x in families)),
        "families_missing": audit.get("families_missing"), "n_records": audit.get("n_records", audit.get("records")),
        "volume_preservation_status": audit.get("volume_preservation_status"),
    }


def build_recovery_report(workflow_root: Path, project_root: Path) -> dict[str, Any]:
    workflow_root = workflow_root.resolve()
    project_root = project_root.resolve()
    if not workflow_root.is_dir():
        raise FileNotFoundError(f"Workflow root not found: {workflow_root}")
    try:
        workflow_root.relative_to((project_root / "research_runs").resolve())
    except ValueError as exc:
        raise ValueError("Workflow root must be inside this project's research_runs directory") from exc

    cli_path = workflow_root / "preflight/cli_arguments.json"
    provenance_path = workflow_root / "preflight/dataset_provenance.json"
    preflight_path = workflow_root / "preflight/frozen_baseline_integrity.json"
    postflight_path = workflow_root / "postflight/frozen_baseline_integrity.json"
    protocol_path = workflow_root / "confirmatory_protocol_draft.json"
    final_report_path = workflow_root / "V6_DEVELOPMENT_COMPLETION_REPORT.json"

    required_inputs = {p.name: p.is_file() for p in (cli_path, provenance_path, preflight_path, postflight_path, protocol_path)}
    cli = read_json(cli_path) if cli_path.is_file() else {}
    provenance = read_json(provenance_path) if provenance_path.is_file() else {}
    preflight = read_json(preflight_path) if preflight_path.is_file() else {}
    recorded_postflight = read_json(postflight_path) if postflight_path.is_file() else {}
    protocol = read_json(protocol_path) if protocol_path.is_file() else {}
    current_baseline = verify_current_baseline(project_root)

    audit_root = workflow_root / "audits"
    audit_paths = {
        "browser_static_contract": audit_root / "browser_static_contract.json",
        "prediction_artifact_inventory": audit_root / "prediction_artifact_inventory.json",
        "detector_metrics": audit_root / "detector_fpr_recall_by_model_seed_split_role_family.csv",
        "predictions": audit_root / "model_window_predictions_all_conditions.csv",
        "paired_volume_summary": audit_root / "paired_volume_condition_summary.json",
        "paired_risk_proxy_summary": audit_root / "paired_volume_risk_proxy_summary.json",
        "counterfactual_summary": audit_root / "counterfactual_dual_accounting_summary.json",
        "fpr_root_cause": audit_root / "fpr_root_cause_command.json",
        "risk_proxy_execution": audit_root / "risk_proxy_calibration_execution.json",
        "reference_model_execution": audit_root / "reference_model_execution_audit.json",
        "reference_model_config": audit_root / "reference_model_config_budget.json",
        "module_inventory": audit_root / "module_inventory_command.json",
        "model_budget_inventory": audit_root / "model_budget_command.json",
    }
    artifact_checks: dict[str, Any] = {}
    for name, path in audit_paths.items():
        item: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
        if path.suffix.lower() == ".csv":
            item.update(csv_info(path))
        elif path.is_file():
            payload = read_json(path)
            item["status"] = payload.get("status")
            item["error"] = payload.get("error") or payload.get("_read_error")
            if name == "predictions" or name == "detector_metrics":
                item.update(csv_info(path))
            if name == "browser_static_contract":
                item["manual_browser_acceptance"] = False
        artifact_checks[name] = item

    conditions = {mode: _condition_audit(workflow_root, mode) for mode in ("volume_changing", "volume_preserved")}
    twin_report = workflow_root / "topology_twin_collegemsg/topology_twin_report.json"
    twin_gate = workflow_root / "topology_twin_collegemsg/topology_twin_gate.json"
    lm_trace = workflow_root / "lmstudio_runtime/trace.json"
    lm_status_path = workflow_root / "lmstudio_runtime/probe_status.json"
    agentic_summary_path = workflow_root / "agentic_pilot/v6_agentic_pilot_summary.json"
    observer_path = workflow_root / "pipeline_observer/pipeline_observer_summary.json"
    cascade_path = workflow_root / "cascade_simulation/cascade_mitigation_sensitivity.json"

    def payload_status(path: Path, key: str = "status") -> Any:
        return read_json(path).get(key) if path.is_file() else None

    suite_contexts = []
    for p in sorted((workflow_root / "conditions").rglob("v6_workflow_run_context.json")) if (workflow_root / "conditions").exists() else []:
        row = read_json(p)
        suite_contexts.append({"path": str(p), "condition": row.get("condition"), "n_success": row.get("n_success"), "n_requested": row.get("n_requested"), "seed_count": len(row.get("seeds_requested", [])) if isinstance(row.get("seeds_requested"), list) else None})

    checks = {
        "preflight_frozen_baseline_recorded_pass": preflight.get("status") == "passed",
        "current_frozen_baseline_intact": current_baseline.get("status") == "passed",
        "dataset_provenance_present": bool(provenance_path.is_file() and provenance.get("sha256")),
        "protocol_draft_present_and_holdout_not_accessed": bool(protocol_path.is_file() and protocol.get("holdout_accessed") is False),
        "volume_changing_injection_audit_complete": conditions["volume_changing"].get("status") == "complete",
        "volume_preserved_injection_audit_complete": conditions["volume_preserved"].get("status") == "complete",
        "detector_metric_artifact_nonempty": int((artifact_checks.get("detector_metrics") or {}).get("rows") or 0) > 0,
        "all_conditions_have_suite_contexts": all(any(x.get("condition") == mode for x in suite_contexts) for mode in ("volume_changing", "volume_preserved")),
        "twin_report_present": twin_report.is_file(),
        "twin_gate_present": twin_gate.is_file(),
        "lm_studio_probe_runtime_verified": payload_status(lm_status_path) == "runtime_verified",
        "agentic_pilot_complete": payload_status(agentic_summary_path) == "complete",
        "pipeline_observer_complete": payload_status(observer_path) == "complete",
        "browser_static_source_contract_passed": payload_status(audit_paths["browser_static_contract"]) == "pass_source_contract_only",
        "manual_browser_acceptance_completed": False,
        "counterfactual_descriptive_accounting_available": payload_status(audit_paths["counterfactual_summary"]) == "complete_descriptive",
        "paired_volume_summary_descriptive": payload_status(audit_paths["paired_volume_summary"]) == "complete_descriptive",
        "fpr_root_cause_audit_descriptive": payload_status(audit_paths["fpr_root_cause"]) == "complete_descriptive",
        "reference_models_registered_and_scored": payload_status(audit_paths["reference_model_execution"]) == "complete",
        "confirmatory_holdout_used": False,
    }
    artifact_inventory = []
    for path in sorted(workflow_root.rglob("*")):
        if path.is_file() and path.name != "V6_DEVELOPMENT_CRASH_RECOVERY_REPORT.json":
            try:
                artifact_inventory.append({"path": str(path.relative_to(workflow_root)), "bytes": path.stat().st_size})
            except OSError:
                pass
    authoritative_exists = final_report_path.is_file()
    required_integrity_check_names = (
        "preflight_frozen_baseline_recorded_pass",
        "current_frozen_baseline_intact",
        "dataset_provenance_present",
        "protocol_draft_present_and_holdout_not_accessed",
    )
    required_integrity_checks_pass = all(checks.get(name) is True for name in required_integrity_check_names)
    report = {
        "schema_version": "v6_development_workflow_crash_recovery_v1.4.1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "RECOVERED_ARTIFACT_INVENTORY_REVIEW_REQUIRED",
        "workflow_root": str(workflow_root),
        "crash_context": "Workflow reached final readiness assembly but failed because readiness['decision'] was read before it was assigned.",
        "original_authoritative_report_exists": authoritative_exists,
        "authoritative_readiness_reconstructed": False,
        "reason_not_reconstructed": "This recovery tool inventories artifacts and reports conservative evidence checks; it does not fabricate the original in-memory readiness object or overwrite the canonical completion report.",
        "preflight_cli_arguments": cli,
        "dataset_provenance": provenance,
        "preflight_baseline_record": preflight,
        "recorded_postflight_baseline_record": recorded_postflight,
        "current_baseline_verification": current_baseline,
        "required_metadata_presence": required_inputs,
        "suite_context_artifacts": suite_contexts,
        "condition_injection_audits": conditions,
        "artifacts": artifact_checks,
        "other_run_artifacts": {
            "twin_report": {"exists": twin_report.is_file(), "path": str(twin_report), "status": payload_status(twin_report, "skill_gate_status")},
            "twin_gate": {"exists": twin_gate.is_file(), "path": str(twin_gate), "status": payload_status(twin_gate)},
            "lm_studio_trace": {"exists": lm_trace.is_file(), "path": str(lm_trace), "status": payload_status(lm_trace)},
            "lm_studio_probe_status": {"exists": lm_status_path.is_file(), "path": str(lm_status_path), "status": payload_status(lm_status_path)},
            "agentic_summary": {"exists": agentic_summary_path.is_file(), "path": str(agentic_summary_path), "status": payload_status(agentic_summary_path)},
            "pipeline_observer": {"exists": observer_path.is_file(), "path": str(observer_path), "status": payload_status(observer_path)},
            "cascade_simulation": {"exists": cascade_path.is_file(), "path": str(cascade_path), "status": payload_status(cascade_path)},
        },
        "evidence_checks": checks,
        "required_integrity_checks_pass": required_integrity_checks_pass,
        "checks_requiring_manual_or_empirical_review": [name for name, passed in checks.items() if passed is False and name not in required_integrity_check_names],
        "manual_browser_acceptance_performed": False,
        "independent_risk_impact_labels_available": False,
        "native_social_anomaly_labels_available": False,
        "observed_mitigation_effects_validated": False,
        "confirmatory_holdout_touched": False,
        "artifact_file_count": len(artifact_inventory),
        "artifact_inventory": artifact_inventory,
        "next_step": "Review this recovery report, then rerun the patched workflow into a new output root if an authoritative V6_DEVELOPMENT_COMPLETION_REPORT.json is required. The prior outputs remain available and this tool has not rerun or changed experiments.",
    }
    return report


def discover_latest_interrupted(project_root: Path) -> Path:
    runs = project_root / "research_runs"
    candidates = []
    if runs.is_dir():
        for p in runs.glob("v6_remaining_workflow_*"):
            if p.is_dir() and (p / "postflight/frozen_baseline_integrity.json").is_file() and (p / "confirmatory_protocol_draft.json").is_file() and not (p / "V6_DEVELOPMENT_COMPLETION_REPORT.json").is_file():
                candidates.append(p)
    if not candidates:
        raise FileNotFoundError("No interrupted v6_remaining_workflow run found (needs postflight/frozen_baseline_integrity.json and confirmatory_protocol_draft.json, with no final readiness report). Pass --workflow-root explicitly if the run uses a different name.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow-root", help="Path to an existing v6_remaining_workflow_* output directory")
    parser.add_argument("--latest", action="store_true", help="Automatically select latest interrupted v6 workflow under research_runs/")
    parser.add_argument("--project-root", default=str(ROOT), help="Project root (default: parent of scripts directory)")
    args = parser.parse_args()
    project = Path(args.project_root).expanduser().resolve()
    if bool(args.workflow_root) == bool(args.latest):
        parser.error("provide exactly one of --workflow-root or --latest")
    try:
        workflow = Path(args.workflow_root).expanduser().resolve() if args.workflow_root else discover_latest_interrupted(project)
        report = build_recovery_report(workflow, project)
        out = workflow / "V6_DEVELOPMENT_CRASH_RECOVERY_REPORT.json"
        out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "workflow_root": str(workflow), "recovery_report": str(out), "artifact_file_count": report["artifact_file_count"], "required_integrity_checks_pass": report["required_integrity_checks_pass"], "authoritative_report_reconstructed": False, "current_frozen_baseline": report["current_baseline_verification"]["status"], "confirmatory_holdout_touched": False}, indent=2))
        return 0
    except Exception as exc:
        print(f"RECOVERY FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())

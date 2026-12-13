#!/usr/bin/env python3
"""Run a safe consolidated engineering/readiness audit for the Temporal SNA framework.

This command never launches the one-shot confirmatory holdout and never changes
thresholds, model selection, project source, baseline files, or datasets. It can run
explicitly requested existing audits and an optional test suite, saving all outputs.
Missing independent data is reported as BLOCKED_DATA, not as a pass or code defect.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_MODULES = {
    "temporal_ingestion": ["app/ingestion/base_adapter.py", "app/ingestion/generic_adapter.py", "app/streaming/replay_engine.py"],
    "stream_integrity_monitoring": ["app/streaming/quality_monitor.py", "app/streaming/observed_replay_engine.py", "scripts/audit_stream_integrity.py"],
    "temporal_sna": ["app/sna/sna_engine.py", "app/research/sna_extensions.py", "app/research/representation.py"],
    "anomaly_detection": ["app/anomaly/engine.py", "app/research/score_audit.py", "scripts/audit_detector_false_alarm_root_cause.py"],
    "model_evaluation": ["app/research/evaluation.py", "app/research/execution_contract.py", "scripts/audit_model_expansion_suite.py"],
    "risk_label_contract": ["app/research/independent_risk_label_contract.py", "app/research/learned_risk.py"],
    "dual_society_observatory": ["app/dual_society/service.py", "app/dual_society/api.py", "scripts/run_dual_society_observatory.py", "scripts/audit_dual_society_observatory.py"],
    "counterfactual_mitigation": ["app/research/mitigation_comparison.py", "app/research/synthetic_mitigation_outcomes.py", "scripts/audit_counterfactual_integrity.py"],
    "topology_twin": ["app/research/topology_digital_twin.py", "app/research/twin_surrogate.py", "scripts/run_v6_topology_twin.py"],
    "representation_and_generalization": ["app/research/representation_parity.py", "app/research/cross_dataset_evaluation.py", "compare_research_representation.py", "evaluate_cross_dataset.py"],
    "agent_runtime": ["app/agent/lm_studio_client.py", "verify_local_lm_studio.py"],
    "research_jobs": ["app/research/job_manager.py", "app/api/research_routes.py", "scripts/acceptance_smoke.py"],
    "confirmatory_protocol_guard": ["app/research/confirmatory_holdout.py", "app/research/protocol_guard.py", "docs/PUBLIC_SCIENTIFIC_COMPLETION_AND_CONFIRMATORY_HOLDOUT.md"],
    "provenance_manifest": ["app/research/provenance_manifest.py", "scripts/create_research_provenance_manifest.py"],
}

DATA_DEPENDENT_GATES = {
    "paired_dual_society_real_run": "A post-patch run must pass its actual source-hash, schedule and database/artifact integrity audit; independent annotation remains a separate review gate.",
    "per_window_injection_volume_integrity": "Require injection rows with stable IDs, success flags, baseline/final per-window event counts and computed volume-change ratios.",
    "traditional_detector_quality": "Require run-level predictions and an independent review of the reported false-positive issue; this audit never retunes thresholds.",
    "risk_calibration": "Requires appropriate labels; rule-based detector scores or synthetic injection labels are not independent impact labels.",
    "representation_parity": "Requires clean candidate and frozen-baseline feature tables from the same unchanged inputs and comparable settings.",
    "native_temporal_anomaly_labels": "Requires suitable native or independently annotated temporal-window labels; CollegeMsg alone does not provide them.",
    "cross_dataset_generalization": "Requires independently sourced target data and valid target labels; target test labels cannot be used for source model/threshold selection.",
    "lm_studio_inference": "Requires a successful local inference trace from the target workstation; source availability or /v1/models alone is insufficient.",
    "topology_twin_skill": "Requires the held-out skill confidence interval and evidence that the chronological test tail was untouched during development.",
    "fixed_vs_agent_policy_comparison": "Requires matched scenarios, frozen policies, comparable action budgets and complete outcome/cost metrics.",
    "browser_manual_acceptance": "Requires actual browser interaction; HTTP and static-contract tests cannot establish click/lifecycle correctness.",
    "observed_real_world_mitigation": "Requires independently measured real intervention outcomes; graph-copy simulation cannot satisfy this gate.",
    "final_confirmatory_holdout": "Requires a frozen protocol and genuinely unseen data; this script deliberately never launches or consumes it.",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_baseline(project: Path) -> dict:
    manifest_path = project / "experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json"
    if not manifest_path.is_file():
        return {"status": "FAIL_MISSING_BASELINE_MANIFEST", "expected": 61, "verified": 0, "mismatches": [str(manifest_path)]}
    try:
        obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "FAIL_UNREADABLE_BASELINE_MANIFEST", "expected": 61, "verified": 0, "mismatches": [f"{type(exc).__name__}: {exc}"]}
    hashes = obj.get("hashes_sha256")
    if not isinstance(hashes, dict) or len(hashes) != 61:
        return {"status": "FAIL_BASELINE_MANIFEST_SHAPE", "expected": 61, "verified": 0, "mismatches": [f"hash count was {len(hashes) if isinstance(hashes, dict) else 'invalid'}"]}
    mismatches = []
    for raw, expected in hashes.items():
        rel = Path(str(raw).replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts:
            mismatches.append({"path": raw, "reason": "unsafe_path"})
            continue
        path = project / rel
        actual = sha256_file(path) if path.is_file() else None
        if actual != str(expected).lower():
            mismatches.append({"path": str(raw), "expected": str(expected), "actual": actual})
    return {"status": "PASS" if not mismatches else "FAIL_HASH_MISMATCH", "expected": len(hashes), "verified": len(hashes) - len(mismatches), "mismatches": mismatches}


def run_command(command: list[str], *, cwd: Path, timeout: int = 1800) -> dict:
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
        return {"status": "PASS" if result.returncode == 0 else "FAIL", "returncode": result.returncode, "command": command, "stdout_tail": result.stdout[-6000:], "stderr_tail": result.stderr[-6000:]}
    except subprocess.TimeoutExpired as exc:
        return {"status": "TIMEOUT", "command": command, "timeout_seconds": timeout, "stdout_tail": str(exc.stdout or "")[-3000:], "stderr_tail": str(exc.stderr or "")[-3000:]}
    except OSError as exc:
        return {"status": "ERROR", "command": command, "error": f"{type(exc).__name__}: {exc}"}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-tests", action="store_true", help="Run the full test suite; does not run confirmatory research")
    parser.add_argument("--suite-root", help="Existing research suite root; run the descriptive v6 artifact audit")
    parser.add_argument("--dual-society-run", help="Existing single Dual Society run directory to audit")
    parser.add_argument("--stream-csv", help="Optional event CSV to audit (read-only)")
    parser.add_argument("--verify-lm-inference", action="store_true", help="Send a minimal prompt to a LOCAL LM Studio server; opt-in")
    parser.add_argument("--lm-studio-url", default="http://127.0.0.1:1234")
    parser.add_argument("--lm-studio-model", default="qwen/qwen3-4b-2507")
    parser.add_argument("--browser-base-url", help="Optional read-only HTTP/OpenAPI/WebSocket smoke; not manual browser acceptance")
    parser.add_argument("--evidence-report", action="append", default=[], metavar="GATE=JSON_PATH", help="Attach an existing JSON report to a named scientific gate; repeat as needed. This records evidence but does not auto-pass scientific gates.")
    args = parser.parse_args(argv)

    project = Path(args.project_root).expanduser().resolve()
    if not project.is_dir():
        parser.error(f"--project-root does not exist: {project}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.output_dir).expanduser() if args.output_dir else project / "research_runs" / f"framework_completion_audit_{stamp}"
    if not out.is_absolute():
        out = project / out
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    baseline = verify_frozen_baseline(project)
    module_rows = []
    for name, paths in REQUIRED_MODULES.items():
        missing = [rel for rel in paths if not (project / rel).is_file()]
        module_rows.append({"module": name, "status": "PASS_SOURCE_PRESENT" if not missing else "FAIL_SOURCE_MISSING", "required_files": paths, "missing_files": missing})
    module_failures = [row for row in module_rows if row["status"] != "PASS_SOURCE_PRESENT"]

    patch_state = {}
    run_script = project / "scripts/run_dual_society_observatory.py"
    audit_script = project / "scripts/audit_dual_society_observatory.py"
    run_text = run_script.read_text(encoding="utf-8") if run_script.exists() else ""
    audit_text = audit_script.read_text(encoding="utf-8") if audit_script.exists() else ""
    patch_state["v1_5_5_local_checksum_fix"] = "PRESENT" if "def _source_dataset_sha256" in run_text and "file_sha256" in run_text else "MISSING_OR_UNVERIFIED"
    patch_state["v1_5_5_blinded_case_alignment_fix"] = "PRESENT" if "def _annotation_case_alignment_errors" in audit_text and "review_case_id values do not match" in audit_text else "MISSING_OR_UNVERIFIED"

    scientific = {name: {"status": "BLOCKED_DATA_OR_EVIDENCE", "required_evidence": requirement} for name, requirement in DATA_DEPENDENT_GATES.items()}
    optional_checks = {}
    if args.run_tests:
        optional_checks["full_test_suite"] = run_command([sys.executable, "-m", "pytest", "-q"], cwd=project, timeout=2400)
    else:
        optional_checks["full_test_suite"] = {"status": "NOT_RUN", "reason": "Pass --run-tests to execute pytest -q."}

    if args.dual_society_run:
        run_dir = Path(args.dual_society_run).expanduser().resolve()
        result = run_command([sys.executable, "scripts/audit_dual_society_observatory.py", "--run-dir", str(run_dir)], cwd=project, timeout=180)
        optional_checks["dual_society_audit_command"] = result
        report_path = run_dir / "dual_society_evidence_audit.json"
        if report_path.is_file():
            try:
                rpt = json.loads(report_path.read_text(encoding="utf-8"))
                gate_status = "PASS_INTEGRITY_REVIEW_REQUIRED" if rpt.get("integrity_pass") is True else "FAIL_INTEGRITY"
                scientific["paired_dual_society_real_run"] = {"status": gate_status, "report_path": str(report_path), "warnings": rpt.get("warnings", []), "errors": rpt.get("errors", []), "review_still_required": True}
            except (OSError, json.JSONDecodeError) as exc:
                scientific["paired_dual_society_real_run"] = {"status": "FAIL_REPORT_UNREADABLE", "error": f"{type(exc).__name__}: {exc}"}
        else:
            scientific["paired_dual_society_real_run"] = {"status": "FAIL_AUDIT_REPORT_MISSING", "audit_command": result}
    else:
        optional_checks["dual_society_audit_command"] = {"status": "NOT_RUN", "reason": "Pass --dual-society-run with an existing run directory."}

    if args.suite_root:
        suite_root = Path(args.suite_root).expanduser().resolve()
        dest = out / "suite_gap_audit"
        cmd = [sys.executable, "scripts/run_v6_comprehensive_gap_audit.py", "--suite-root", str(suite_root), "--output-dir", str(dest)]
        result = run_command(cmd, cwd=project, timeout=300)
        optional_checks["suite_gap_audit_command"] = result
        report_path = dest / "v6_comprehensive_gap_audit.json"
        if report_path.is_file():
            scientific["suite_artifact_diagnostics"] = {"status": "DESCRIPTIVE_AUDIT_WRITTEN", "report_path": str(report_path), "interpretation": "Artifact diagnostics only; not a scientific pass."}
    else:
        optional_checks["suite_gap_audit_command"] = {"status": "NOT_RUN", "reason": "Pass --suite-root with a completed suite to audit its artifacts."}

    if args.stream_csv:
        stream_out = out / "stream_input_audit"
        cmd = [sys.executable, "scripts/audit_stream_integrity.py", "--input", str(Path(args.stream_csv).expanduser().resolve()), "--output-dir", str(stream_out)]
        result = run_command(cmd, cwd=project, timeout=300)
        optional_checks["stream_input_audit_command"] = result
        report_path = stream_out / "stream_input_integrity_report.json"
        if report_path.is_file():
            try:
                stream_report = json.loads(report_path.read_text(encoding="utf-8"))
                scientific["stream_data_integrity"] = {"status": stream_report.get("status", "UNKNOWN"), "report_path": str(report_path), "derived_counts": stream_report.get("derived_counts", {})}
            except (OSError, json.JSONDecodeError):
                scientific["stream_data_integrity"] = {"status": "FAIL_REPORT_UNREADABLE", "report_path": str(report_path)}
    else:
        optional_checks["stream_input_audit_command"] = {"status": "NOT_RUN", "reason": "Pass --stream-csv to audit a source CSV read-only."}

    if args.verify_lm_inference:
        parsed = urlparse(args.lm_studio_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            optional_checks["lm_studio_inference"] = {"status": "REFUSED_NON_LOOPBACK", "remote_fallback": False}
        else:
            try:
                from app.agent.lm_studio_client import LMStudioClient
                client = LMStudioClient({"enabled": True, "base_url": args.lm_studio_url, "model": args.lm_studio_model, "timeout_seconds": 15, "max_tokens": 12, "temperature": 0})
                models = client.list_models()
                matched = args.lm_studio_model in models or any(x.endswith("/" + args.lm_studio_model.split("/")[-1]) for x in models)
                reply = client.chat("You are a runtime verification probe. Do not request or expose private data.", "Reply with the single word READY.") if matched else None
                report = {"status": "LOCAL_INFERENCE_OBSERVED" if reply else ("SERVICE_READY_MODEL_NOT_FOUND" if models else "UNAVAILABLE"), "base_url": args.lm_studio_url, "requested_model": args.lm_studio_model, "available_models": models, "model_match": matched, "successful_inference": bool(reply and reply.strip()), "reply_sha256": hashlib.sha256(reply.encode("utf-8")).hexdigest() if reply else None, "reply_text_saved": False, "last_error": client._last_error, "remote_fallback": False}
                optional_checks["lm_studio_inference"] = report
                write_json(out / "lm_studio_inference_probe.json", report)
                scientific["lm_studio_inference"] = {"status": report["status"], "report_path": str(out / "lm_studio_inference_probe.json"), "claim_allowed": bool(reply and reply.strip())}
            except Exception as exc:
                optional_checks["lm_studio_inference"] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "remote_fallback": False}
    else:
        optional_checks["lm_studio_inference"] = {"status": "NOT_RUN", "reason": "Opt in with --verify-lm-inference; only loopback endpoints are allowed."}

    if args.browser_base_url:
        optional_checks["read_only_http_smoke"] = run_command([sys.executable, "scripts/acceptance_smoke.py", "--base-url", args.browser_base_url], cwd=project, timeout=120)
        optional_checks["manual_browser_acceptance"] = {"status": "STILL_REQUIRED", "note": "The HTTP/OpenAPI/WebSocket smoke does not click controls or inspect the browser console."}
    else:
        optional_checks["read_only_http_smoke"] = {"status": "NOT_RUN", "reason": "Pass --browser-base-url to run the read-only smoke."}
        optional_checks["manual_browser_acceptance"] = {"status": "MANUAL_REQUIRED"}

    # These are deliberately not inferred from code presence or smoke checks.
    scientific["risk_calibration"]["status"] = "BLOCKED_DATA"
    scientific["representation_parity"]["status"] = "BLOCKED_REFERENCE_FEATURE_TABLES"
    scientific["native_temporal_anomaly_labels"]["status"] = "BLOCKED_INDEPENDENT_LABELS"
    scientific["cross_dataset_generalization"]["status"] = "BLOCKED_INDEPENDENT_TARGET_DATA_AND_LABELS"
    scientific["observed_real_world_mitigation"]["status"] = "BLOCKED_NO_OBSERVED_INTERVENTION_OUTCOMES"
    scientific["final_confirmatory_holdout"]["status"] = "NOT_RUN_BY_DESIGN"

    # Optional report attachment is traceability only. A report file can be stale,
    # have inspected test data, or contain only a contract check; no generic report
    # attachment is automatically promoted to a scientific PASS.
    attached_evidence = []
    for specification in args.evidence_report:
        if "=" not in specification:
            parser.error(f"--evidence-report must be GATE=JSON_PATH, got {specification!r}")
        gate, raw_path = specification.split("=", 1)
        gate = gate.strip()
        if gate not in scientific:
            parser.error(f"Unknown scientific gate {gate!r}. Valid gates: {sorted(scientific)}")
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            scientific[gate] = {"status": "FAIL_EVIDENCE_REPORT_MISSING", "evidence_path": str(path)}
            attached_evidence.append({"gate": gate, "path": str(path), "status": "MISSING"})
            continue
        try:
            evidence_obj = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(evidence_obj, dict):
                raise ValueError("JSON evidence must be an object")
        except Exception as exc:
            scientific[gate] = {"status": "FAIL_EVIDENCE_REPORT_UNREADABLE", "evidence_path": str(path), "error": f"{type(exc).__name__}: {exc}"}
            attached_evidence.append({"gate": gate, "path": str(path), "status": "UNREADABLE"})
            continue
        raw_status = evidence_obj.get("skill_gate_status") or evidence_obj.get("status") or evidence_obj.get("gate_status") or evidence_obj.get("execution_status") or "STATUS_NOT_DECLARED"
        if gate == "topology_twin_skill":
            selection = evidence_obj.get("forecast_selection", {}) if isinstance(evidence_obj.get("forecast_selection"), dict) else {}
            skill_ci = selection.get("moving_block_bootstrap_skill_ci", {}) if isinstance(selection.get("moving_block_bootstrap_skill_ci"), dict) else {}
            raw_status = evidence_obj.get("skill_gate_status") or evidence_obj.get("held_out_skill_gate", {}).get("status") if isinstance(evidence_obj.get("held_out_skill_gate"), dict) else evidence_obj.get("skill_gate_status") or skill_ci.get("status") or raw_status
            mapped = "RESULT_PRESENT_REQUIRES_UNTOUCHED_TEST_REVIEW" if raw_status == "PASS_HELDOUT_SKILL_WITH_CI" else ("FAIL_HELDOUT_SKILL" if str(raw_status).startswith("FAIL_HELDOUT") else "INCONCLUSIVE_OR_REVIEW_REQUIRED")
        elif gate == "paired_dual_society_real_run":
            mapped = "PASS_INTEGRITY_REVIEW_REQUIRED" if evidence_obj.get("integrity_pass") is True else ("FAIL_INTEGRITY" if evidence_obj.get("integrity_pass") is False else "RESULT_PRESENT_REVIEW_REQUIRED")
        elif gate == "final_confirmatory_holdout" and "DO_NOT_REUSE" in str(raw_status):
            mapped = "CONSUMED_DO_NOT_REUSE"
        else:
            mapped = "EVIDENCE_PRESENT_REVIEW_REQUIRED"
        scientific[gate] = {"status": mapped, "reported_status": str(raw_status), "evidence_path": str(path), "review_required": True, "automatic_scientific_pass": False}
        attached_evidence.append({"gate": gate, "path": str(path), "status": mapped, "reported_status": str(raw_status)})

    critical_failures = []
    if baseline["status"] != "PASS":
        critical_failures.append("frozen_baseline")
    if args.run_tests and optional_checks.get("full_test_suite", {}).get("status") != "PASS":
        critical_failures.append("full_test_suite")
    if module_failures:
        critical_failures.extend(row["module"] for row in module_failures)
    if patch_state["v1_5_5_local_checksum_fix"] != "PRESENT" or patch_state["v1_5_5_blinded_case_alignment_fix"] != "PRESENT":
        critical_failures.append("v1.5.5_dual_society_integrity_patch")
    report = {
        "schema_version": "temporal_sna_framework_completion_audit_v1.6",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project),
        "output_dir": str(out),
        "status": "ENGINEERING_PREFLIGHT_FAIL" if critical_failures else "ENGINEERING_PREFLIGHT_PASS_WITH_SCIENTIFIC_BLOCKERS",
        "critical_failures": critical_failures,
        "frozen_baseline": baseline,
        "module_source_inventory": module_rows,
        "v1_5_5_patch_state": patch_state,
        "optional_checks": optional_checks,
        "attached_evidence_reports": attached_evidence,
        "scientific_gates": scientific,
        "confirmatory_holdout_launched": False,
        "policy": [
            "Source presence and passing tests are not proof of model effectiveness.",
            "Missing independent data/labels are reported as blocked, not passed.",
            "The final confirmatory holdout is never launched by this script.",
            "The local LLM inference probe is opt-in and loopback-only.",
            "HTTP smoke results do not replace manual browser acceptance.",
        ],
        "next_actions": [
            "Run a fresh patched Dual Society paired experiment and audit its own output directory.",
            "Audit per-injection and per-window volume integrity before comparing detectors.",
            "Investigate detector false positives and calibrate only on development/validation data.",
            "Generate matched clean feature tables for representation parity.",
            "Supply independent labels/data for risk learning and cross-dataset generalization.",
            "Obtain a Twin held-out skill report with the complete 95% block-bootstrap CI and untouched-test evidence.",
            "Compare frozen fixed and agent-selected mitigation policies on matched scenarios.",
            "Complete real browser lifecycle tests and document clean-environment reproducibility.",
            "Freeze the full protocol before the one-shot confirmatory evaluation; this command did not run it.",
        ],
    }
    write_json(out / "framework_completion_audit.json", report)
    rows = []
    rows.append({"area": "frozen_baseline", "status": baseline["status"], "detail": f"{baseline.get('verified', 0)}/{baseline.get('expected', 61)} hashes verified"})
    rows.extend({"area": f"module:{r['module']}", "status": r["status"], "detail": ";".join(r["missing_files"]) or "all required files present"} for r in module_rows)
    rows.extend({"area": f"scientific:{k}", "status": v.get("status", "UNKNOWN"), "detail": v.get("required_evidence", v.get("note", ""))} for k, v in scientific.items())
    import csv
    with (out / "framework_completion_status.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["area", "status", "detail"])
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"status": report["status"], "output_dir": str(out), "baseline": baseline["status"], "modules_missing": [r["module"] for r in module_failures], "holdout_launched": False}, indent=2))
    return 2 if critical_failures else 0

if __name__ == "__main__":
    raise SystemExit(main())

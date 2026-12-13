#!/usr/bin/env python3
"""Consolidate recorded evidence and remaining blockers for the Temporal SNA study."""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _first_status(payload: dict[str, Any] | None, keys: tuple[str, ...]) -> str | None:
    if not payload:
        return None
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def build_report(
    project_root: Path,
    public_suite: Path | None,
    elliptic_report_path: Path | None,
    *,
    social_bot_report_path: Path | None = None,
    temporal_social_report_path: Path | None = None,
    risk_contract_path: Path | None = None,
    learned_risk_report_path: Path | None = None,
    mitigation_outcome_report_path: Path | None = None,
) -> dict[str, Any]:
    project_root = project_root.resolve()
    manifest = read_json(public_suite / "public_dataset_run_manifest.json") if public_suite else None
    readiness = read_json(public_suite / "scientific_readiness_audit.json") if public_suite else None
    twin = read_json(public_suite / "topology_digital_twin" / "topology_twin_report.json") if public_suite else None
    elliptic = read_json(elliptic_report_path)
    social_bot = read_json(social_bot_report_path)
    temporal_social = read_json(temporal_social_report_path)
    risk_contract = read_json(risk_contract_path)
    learned_risk = read_json(learned_risk_report_path)
    mitigation_outcomes = read_json(mitigation_outcome_report_path)
    if mitigation_outcomes is None and public_suite:
        mitigation_outcomes = read_json(public_suite / "synthetic_mitigation_outcomes" / "synthetic_mitigation_outcomes.json")
    if mitigation_outcomes is None and manifest:
        possible = manifest.get("synthetic_mitigation_outcomes", {})
        mitigation_outcomes = possible if isinstance(possible, dict) else None

    pytest_ini = project_root / "pytest.ini"
    pytest_config = pytest_ini.read_text(encoding="utf-8").lower() if pytest_ini.is_file() else ""
    pytest_discovery = "PASS" if "backups" in pytest_config and ".patch_staging" in pytest_config else "FAIL_OR_NOT_CONFIGURED"
    suite_complete = bool(manifest and manifest.get("execution_complete") is True)
    holdout = (manifest or {}).get("confirmatory_holdout_lock", {}) or {}
    holdout_status = str(holdout.get("status") or "NOT_REQUESTED")
    twin_gate = (twin or {}).get("scientific_gate", {}) or {}
    twin_status = _first_status(twin_gate, ("status",)) or _first_status(twin, ("heldout_skill_gate_status", "skill_gate_status", "status")) or "NOT_RUN"
    agent = (readiness or {}).get("agentic_inference", {}) or {}
    agent_status = str(agent.get("status") or "NOT_EVALUATED")
    elliptic_status = str((elliptic or {}).get("status") or "NOT_RUN")
    elliptic_native = bool(elliptic and elliptic.get("native_labels_available") is True and elliptic.get("models"))
    social_account_native = bool(social_bot and social_bot.get("native_labels_available") is True and social_bot.get("target") == "social_account_bot_vs_human" and social_bot.get("models"))
    temporal_native_evaluated = bool(temporal_social and temporal_social.get("native_or_independently_annotated_temporal_labels_available") is True and isinstance(temporal_social.get("test"), dict) and temporal_social.get("test", {}).get("roc_auc") is not None)
    risk_contract_valid = bool(risk_contract and risk_contract.get("status") == "CONTRACT_VALID_FOR_RISK_TRAINING")
    learned_risk_evaluated = bool(learned_risk and learned_risk.get("status") == "complete" and isinstance(learned_risk.get("test"), dict) and learned_risk.get("test", {}).get("rmse_skill_vs_train_mean") is not None)
    mitigation_simulated = bool(mitigation_outcomes and mitigation_outcomes.get("evidence_type") == "controlled_synthetic_ground_truth_known" and mitigation_outcomes.get("per_seed"))
    social_manifest = (manifest or {}).get("dataset", {}) or {}

    gates = {
        "pytest_backup_collection": {"status": pytest_discovery, "evidence": str(pytest_ini) if pytest_ini.is_file() else None},
        "public_collegemsg_execution": {"status": "COMPLETE" if suite_complete else "NOT_COMPLETE_OR_NOT_PROVIDED", "suite_root": str(public_suite) if public_suite else None},
        "elliptic_native_transaction_labels": {
            "status": "RESULTS_AVAILABLE_REVIEW_REQUIRED" if elliptic_native else elliptic_status,
            "report_path": str(elliptic_report_path) if elliptic_report_path else None,
            "target": "Bitcoin transaction illicit-vs-licit classification",
            "not_equivalent_to_social_media_anomaly_or_generic_risk_labels": True,
        },
        "native_social_account_bot_labels": {
            "status": "RESULTS_AVAILABLE_REVIEW_REQUIRED" if social_account_native else (str((social_bot or {}).get("status") or "NOT_RUN")),
            "report_path": str(social_bot_report_path) if social_bot_report_path else None,
            "unit_of_analysis": "account/node",
            "not_temporal_event_anomaly_labels": True,
            "license_warning": "Check dataset terms; MGTAB is CC BY-NC-ND 4.0 and must not be redistributed in this patch.",
        },
        "native_social_temporal_event_anomaly_labels": {
            "status": "RESULTS_AVAILABLE_REVIEW_REQUIRED" if temporal_native_evaluated else (str((temporal_social or {}).get("status") or "BLOCKED_DATA")),
            "report_path": str(temporal_social_report_path) if temporal_social_report_path else None,
            "reason": "Requires native source labels or independently documented human/expert temporal-window annotations aligned to continuous detector scores; node/account labels do not qualify.",
        },
        "generic_learned_risk": {
            "status": "MODEL_EVALUATED_REVIEW_REQUIRED" if learned_risk_evaluated else ("CONTRACT_VALID_MODEL_NOT_EVALUATED" if risk_contract_valid else "BLOCKED_INDEPENDENT_RISK_IMPACT_LABELS_REQUIRED"),
            "contract_path": str(risk_contract_path) if risk_contract_path else None,
            "model_report_path": str(learned_risk_report_path) if learned_risk_report_path else None,
            "contract_valid": risk_contract_valid,
            "independent_test_model_evaluation_available": learned_risk_evaluated,
            "reason": "Labels must independently measure the specified risk/impact target; illicit-vs-licit is a different task.",
        },
        "ai_twin": {
            "status": twin_status,
            "report_path": str(public_suite / "topology_digital_twin" / "topology_twin_report.json") if public_suite else None,
            "scientific_pass": bool(twin and twin_status == "PASS_HELDOUT_SKILL_WITH_CI"),
            "required_evidence": "chronological held-out forecast confidence interval wholly above zero skill versus persistence",
        },
        "synthetic_mitigation_outcome_evaluation": {
            "status": "SIMULATED_OUTCOMES_EVALUATED_REVIEW_REQUIRED" if mitigation_simulated else str((mitigation_outcomes or {}).get("status") or "NOT_RUN"),
            "report_path": str(mitigation_outcome_report_path) if mitigation_outcome_report_path else (str(public_suite / "synthetic_mitigation_outcomes" / "synthetic_mitigation_outcomes.json") if public_suite else None),
            "observed_real_world_intervention_outcomes": False,
        },
        "real_world_causal_intervention_effectiveness": {
            "status": "BLOCKED_NO_OBSERVED_INTERVENTION_OUTCOMES",
            "reason": "Offline replay and graph-copy counterfactual outcomes are simulated; no live platform interventions or independently observed outcomes were performed.",
        },
        "confirmatory_holdout": {
            "status": holdout_status,
            "lock_path": holdout.get("path"),
            "note": "A consumed/partial holdout must not be reused for tuning. A clean one-shot report still requires manual review of protocol, threshold freeze and source hashes.",
        },
        "agentic_inference": {
            "status": agent_status,
            "llm_calls": int(agent.get("total_llm_calls", 0) or 0),
            "successful_llm_actions": int(agent.get("total_successful_llm_actions", 0) or 0),
            "fallback_calls": int(agent.get("total_fallback_calls", 0) or 0),
            "llm_value_claim_allowed": bool(int(agent.get("total_successful_llm_actions", 0) or 0) > 0),
        },
    }
    # Backwards-compatible audit key aliases for reports generated by v1.
    gates["cross_domain_native_label_graph_validation"] = gates["elliptic_native_transaction_labels"]
    gates["natural_social_network_anomaly_labels"] = {
        "status": "RESULTS_AVAILABLE_REVIEW_REQUIRED" if temporal_native_evaluated else "BLOCKED_DATA",
        "reason": "Native temporal event/window labels are required; account-level bot labels and Elliptic transaction labels do not qualify.",
    }
    unresolved = [name for name, row in gates.items() if str(row.get("status", "")).startswith(("BLOCKED", "FAIL", "NOT_RUN", "NOT_COMPLETE", "NOT_REQUESTED", "NOT_EVALUATED", "INCONCLUSIVE", "AWAITING"))]
    # These requirements deliberately cannot be satisfied by source-code presence alone.
    blockers = [
        "native_social_temporal_event_anomaly_labels_and_aligned_test_metrics",
        "independent_risk_impact_labels_and_test_metrics",
        "observed_real_world_intervention_outcomes",
        "untouched_confirmatory_model_comparison_with_reviewed_protocol",
        "successful_local_llm_inference_if_claiming_agentic_value",
    ]
    holdout_consumed = holdout_status in {"EVALUATED_DO_NOT_REUSE", "PARTIAL_TEST_EVALUATION_DO_NOT_REUSE"}
    twin_pass = bool(twin and twin_status == "PASS_HELDOUT_SKILL_WITH_CI")
    agent_llm_pass = agent_status == "LOCAL_LLM_INFERENCE_OBSERVED" and int(agent.get("total_successful_llm_actions", 0) or 0) > 0
    observed_real_world_outcomes = False  # Public replay/simulator results are not field-observed interventions.
    all_scientific_complete = bool(
        suite_complete and temporal_native_evaluated and learned_risk_evaluated
        and risk_contract_valid and mitigation_simulated and observed_real_world_outcomes
        and twin_pass and holdout_consumed and agent_llm_pass
    )
    return {
        "schema_version": "temporal_sna_research_gap_closure_audit_v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SCIENTIFICALLY_INCOMPLETE_BLOCKED" if not all_scientific_complete else "READY_FOR_INDEPENDENT_SCIENTIFIC_REVIEW",
        "all_scientific_gates_complete": all_scientific_complete,
        "gates": gates,
        "unresolved_status_gates": unresolved,
        "structural_scientific_blockers": blockers,
        "interpretation": "This audit separates code coverage, contract validity, executed simulated evaluations, independent label evaluations and observed real-world outcomes. Simulated outcomes never satisfy the observed-intervention gate.",
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--public-suite", default=None, help="Completed CollegeMsg public suite root")
    parser.add_argument("--elliptic-report", default=None, help="elliptic_native_label_validation.json generated by the Elliptic runner")
    parser.add_argument("--social-bot-report", default=None, help="Native account-level bot/human report (not temporal anomaly labels)")
    parser.add_argument("--temporal-social-report", default=None, help="Aligned native/independently annotated temporal social anomaly evaluation report")
    parser.add_argument("--risk-contract", default=None, help="Independent risk-label contract validation JSON")
    parser.add_argument("--learned-risk-report", default=None, help="Learned-risk model evaluation report with independent labels")
    parser.add_argument("--mitigation-outcome-report", default=None, help="Controlled synthetic intervention outcome report")
    parser.add_argument("--output", default="research_runs/audit_reports/research_gap_closure_audit.json")
    args = parser.parse_args()
    project = Path(args.project_root).expanduser().resolve()
    suite = Path(args.public_suite).expanduser().resolve() if args.public_suite else None
    elliptic_path = Path(args.elliptic_report).expanduser().resolve() if args.elliptic_report else None
    social_bot_path = Path(args.social_bot_report).expanduser().resolve() if args.social_bot_report else None
    temporal_social_path = Path(args.temporal_social_report).expanduser().resolve() if args.temporal_social_report else None
    risk_contract_path = Path(args.risk_contract).expanduser().resolve() if args.risk_contract else None
    learned_risk_path = Path(args.learned_risk_report).expanduser().resolve() if args.learned_risk_report else None
    mitigation_outcomes_path = Path(args.mitigation_outcome_report).expanduser().resolve() if args.mitigation_outcome_report else None
    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = project / output
    report = build_report(
        project, suite, elliptic_path,
        social_bot_report_path=social_bot_path,
        temporal_social_report_path=temporal_social_path,
        risk_contract_path=risk_contract_path,
        learned_risk_report_path=learned_risk_path,
        mitigation_outcome_report_path=mitigation_outcomes_path,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"RESEARCH GAP CLOSURE AUDIT: {report['status']}")
    for name, gate in report["gates"].items():
        print(f"{name}: {gate.get('status')}")
    print(f"Report: {output}")
    return 0 if report["all_scientific_gates_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

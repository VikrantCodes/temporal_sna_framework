#!/usr/bin/env python3
"""Audit implemented ML/DL/GNN/SNA/Twin modules without confusing presence with validity."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_ADDED = {"ml.robust_covariance", "gnn.gcn_autoencoder", "gnn.graphsage_autoencoder"}


def build_coverage_report(suite_root: str | Path | None = None) -> dict[str, Any]:
    from app.models.registry import list_models
    from app.research.sna_extensions import feature_inventory
    models = list_models()
    by_family: dict[str, list[str]] = {"ml": [], "dl": [], "gnn": []}
    for item in models:
        family = str(item.get("family", "unknown"))
        if family in by_family:
            by_family[family].append(str(item["name"]))
    sna_features = feature_inventory()
    required_present = sorted(EXPECTED_ADDED & {m["name"] for m in models})
    module_status = {
        "traditional_baseline": {"status": "EXISTING_FROZEN_REFERENCE", "methods": ["Z-score", "EWMA/CUSUM", "weighted fusion", "four-factor risk"]},
        "sna_extensions": {"status": "SOURCE_FEATURES_PRESENT", "feature_count": len(sna_features), "families": sorted({row.get("family", "unknown") for row in sna_features})},
        "ml": {"status": "MODELS_REGISTERED", "count": len(by_family["ml"]), "models": sorted(by_family["ml"])},
        "dl": {"status": "MODELS_REGISTERED", "count": len(by_family["dl"]), "models": sorted(by_family["dl"])},
        "gnn": {"status": "MODELS_REGISTERED", "count": len(by_family["gnn"]), "models": sorted(by_family["gnn"])},
        "feature_state_ai_twin": {"status": "EXISTING_SURROGATE_PRESENT", "note": "The existing AI twin forecasts feature state; its scientific skill still requires held-out review."},
        "topology_ai_twin": {"status": "TOPOLOGY_FORECAST_AND_GRAPH_COPY_WHAT_IF_AVAILABLE", "evaluation_script": "scripts/run_topology_digital_twin_validation.py"},
        "offline_mitigation": {"status": "EXISTING_COUNTERFACTUAL_SIMULATION", "note": "Structural simulations are not real-world causal intervention estimates."},
        "agentic_local_llm": {"status": "LOCAL_ONLY_OPTIONAL", "note": "Only active when the user's local LM Studio model is actually called and recorded."},
    }
    experiment_status = {"status": "NOT_REQUESTED", "suite_root": None, "added_model_runs": {}}
    if suite_root is not None:
        root = Path(suite_root).expanduser().resolve()
        experiment_status = {"status": "INSPECTED", "suite_root": str(root), "added_model_runs": {}}
        seed_dirs = sorted(root.glob("seed_*")) if root.is_dir() else []
        if not seed_dirs and root.is_dir() and (root / "execution_contract.json").is_file():
            seed_dirs = [root]
        if not seed_dirs:
            experiment_status["status"] = "NO_SEED_EXECUTION_CONTRACTS_FOUND"
        for model in sorted(EXPECTED_ADDED):
            rows = []
            for seed_dir in seed_dirs:
                p = seed_dir / "execution_contract.json"
                if not p.is_file():
                    rows.append({"seed": seed_dir.name, "status": "CONTRACT_MISSING"})
                    continue
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    model_rows = data.get("models", {}) or data.get("execution_contract", {}).get("models", {})
                    item = model_rows.get(model, {}) if isinstance(model_rows, dict) else {}
                    rows.append({"seed": seed_dir.name, "status": item.get("status", "NOT_LISTED"), "score_artifact_exists": item.get("score_artifact_exists"), "score_artifact": item.get("score_artifact")})
                except Exception as exc:
                    rows.append({"seed": seed_dir.name, "status": "CONTRACT_PARSE_FAILED", "error": f"{type(exc).__name__}: {exc}"})
            experiment_status["added_model_runs"][model] = rows
    return {
        "schema_version": "advanced_research_method_coverage_v1",
        "status": "SOURCE_COVERAGE_AUDIT_ONLY",
        "registry_model_count": len(models),
        "registered_models": models,
        "family_summary": {key: {"count": len(value), "models": sorted(value)} for key, value in by_family.items()},
        "added_models_present": required_present,
        "added_models_missing": sorted(EXPECTED_ADDED - set(required_present)),
        "sna_feature_inventory": sna_features,
        "module_status": module_status,
        "experiment_status": experiment_status,
        "scientific_evidence_gates": {
            "native_public_dataset_anomaly_labels": "BLOCKED_NOT_PROVIDED_BY_COLLEGEMSG",
            "independent_risk_impact_labels": "BLOCKED_UNTIL_PROVENANCE_DOCUMENTED_LABELS_ARE_SUPPLIED",
            "real_world_mitigation_effects": "NOT_ESTABLISHED_BY_GRAPH_COPY_COUNTERFACTUALS",
            "untouched_final_holdout": "MUST_BE_DEFINED_AFTER_METHOD_AND_THRESHOLD_FREEZE",
            "model_registration_is_not_validation": True,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", help="Optional model suite root to inspect execution_contract.json in each seed directory")
    parser.add_argument("--output", default="research_runs/audit_reports/advanced_research_method_coverage.json")
    args = parser.parse_args()
    report = build_coverage_report(args.suite_root)
    out = Path(args.output).expanduser()
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print("ADVANCED RESEARCH SOURCE COVERAGE: " + ("PASS" if not report["added_models_missing"] else "FAIL"))
    print("Model counts: " + json.dumps(report["family_summary"], sort_keys=True))
    print(f"SNA extension features: {len(report['sna_feature_inventory'])}")
    print("Note: this audit checks source/registry coverage, not empirical detector performance or scientific validity.")
    print(f"Report: {out}")
    return 0 if not report["added_models_missing"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

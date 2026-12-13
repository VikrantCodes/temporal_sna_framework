#!/usr/bin/env python3
"""Recover a missing/invalid Twin skill CI from saved prediction and train-state CSVs."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from app.research.topology_twin_runtime_bridge import compute_twin_skill_ci_from_artifacts, classify_skill_gate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", required=True, help="Existing topology_twin_report.json")
    ap.add_argument("--bootstrap-samples", type=int, default=2000)
    ap.add_argument("--block-length", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="", help="Optional separate repaired report path; defaults to updating the source report")
    a = ap.parse_args()
    p = Path(a.report).expanduser().resolve()
    if not p.is_file():
        print(json.dumps({"status":"INCONCLUSIVE_HELDOUT_SKILL", "error":f"report not found: {p}"}, indent=2))
        return 2
    report = json.loads(p.read_text(encoding="utf-8"))
    ci = compute_twin_skill_ci_from_artifacts(
        p.parent, report, n_bootstrap=max(100, a.bootstrap_samples),
        block_length=a.block_length, seed=a.seed,
    )
    fs = report.get("forecast_selection") if isinstance(report.get("forecast_selection"), dict) else {}
    report["forecast_selection"] = fs
    fs["moving_block_bootstrap_skill_ci"] = ci
    if ci.get("skill") is not None:
        fs["test_skill_vs_persistence"] = ci["skill"]
    gate = classify_skill_gate(ci)
    gate.update({
        "confirmatory_unseen_holdout_attested": bool(ci.get("confirmatory_unseen_holdout_attested", False)),
        "confirmatory_gate_pass": bool(ci.get("confirmatory_unseen_holdout_attested", False) and gate["status"] == "PASS_HELDOUT_SKILL_WITH_CI"),
        "native_anomaly_labels_available": bool(report.get("native_anomaly_labels_available", False)),
        "causal_intervention_effects_validated": bool(report.get("causal_intervention_effects_validated", False)),
        "confirmatory_interpretation": "An operator attestation is not independently verifiable; a development split is not an untouched confirmatory dataset.",
    })
    report["held_out_skill_gate"] = {**ci, **gate}
    report["skill_gate_status"] = gate["status"]
    report["confirmatory_gate_pass"] = gate["confirmatory_gate_pass"]
    target = Path(a.output).expanduser().resolve() if a.output else p
    target.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    gate_path = target.with_name("topology_twin_gate.json")
    gate_path.write_text(json.dumps(gate, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status":gate["status"], "skill_vs_persistence":gate["skill_vs_persistence"], "ci95_low":gate["ci95_low"], "ci95_high":gate["ci95_high"], "n_windows":gate["n_windows"], "recovery_status":ci.get("recovery_status"), "skill_definition":ci.get("skill_definition"), "updated_report":str(target), "gate_report":str(gate_path), "confirmatory_gate_pass":gate["confirmatory_gate_pass"], "recovery_reason":ci.get("recovery_reason")}, indent=2))
    # A scientifically completed calculation is not required to pass the skill gate.
    return 0 if ci.get("recovery_status") == "recomputed_from_saved_heldout_predictions" and gate["n_windows"] >= 3 else 2

if __name__ == "__main__": raise SystemExit(main())

#!/usr/bin/env python
"""
Tier 3 STEP 6 — write the freeze manifest with SHA-256 hashes.
"""

from pathlib import Path
import json
import hashlib
from datetime import datetime, timezone


ROOT = Path(r"C:\Users\tanay\temporal_sna_framework")

EXP_DIR = (
    ROOT / "experiments" / "results"
    / "tier3_20260918_203702_bb1dc4" / "tier3"
)

FILES = {
    "runner_full_py": ROOT / "experiments" / "tier3" / "runner_full.py",
    "mitigation_results_csv": EXP_DIR / "mitigation_results.csv",
    "mitigation_results_corrected_csv": EXP_DIR / "mitigation_results_corrected.csv",
    "mitigation_summary_csv": EXP_DIR / "mitigation_summary.csv",
    "mitigation_summary_pre_fix_csv": EXP_DIR / "mitigation_summary_pre_fix.csv",
    "mitigation_summary_corrected_csv": EXP_DIR / "mitigation_summary_corrected.csv",
    "aggregate_summary_json": EXP_DIR / "aggregate_summary.json",
    "test_tier3_no_action_saturation_py":
        ROOT / "tests" / "test_tier3_no_action_saturation.py",
    "test_tier3_full_py": ROOT / "tests" / "test_tier3_full.py",
    "freeze_audit_json": EXP_DIR / "freeze_audit.json",
}

OUT = EXP_DIR / "TIER3_FREEZE_MANIFEST.json"


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    audit_path = EXP_DIR / "freeze_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None

    manifest = {
        "experiment_id": "tier3_20260918_203702_bb1dc4",
        "status": "FROZEN",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_scope": {
            "n_configurations": 150,
            "n_evaluations": 750,
            "n_actual_interventions": 600,
            "n_no_action_controls": 150,
            "n_actual_interventions_accepted": 42,
        },
        "data_provenance": {
            "dataset": "SNAP Higgs Twitter Temporal Network",
            "evaluation_mode": (
                "historical chronological replay / simulated real-time"
            ),
        },
        "code_state": {
            "runner_full_py": (
                "contains corrected NO_ACTION saturation logic"
            ),
        },
        "bug": {
            "description": (
                "NO_ACTION counterfactual_saturated defaulted to False "
                "when cf_evaluated=False, violating the NO_ACTION "
                "invariant counterfactual_saturated == baseline_saturated"
            ),
            "affected_rows": 90,
            "affected_action": "NO_ACTION",
        },
        "correction": {
            "description": (
                "NO_ACTION counterfactual_saturated now mirrors "
                "baseline_saturated in runner_full.py"
            ),
            "source_location": (
                "experiments/tier3/runner_full.py "
                "FullTier3Runner._run_single result-construction block"
            ),
        },
        "artifacts": {
            "original_raw": "mitigation_results.csv",
            "corrected_raw": "mitigation_results_corrected.csv",
            "pre_fix_summary": "mitigation_summary_pre_fix.csv",
            "authoritative_summary": "mitigation_summary.csv",
            "corrected_summary": "mitigation_summary_corrected.csv",
            "aggregate_summary": "aggregate_summary.json",
        },
        "validation": {
            "no_action_invariants": "all passed (150/150)",
            "regression_tests": "3 passed",
            "freeze_audit": "PASS" if audit and audit.get("VERDICT") == "PASS" else "UNKNOWN",
            "freeze_audit_checks": audit,
        },
        "sha256": {name: sha256(path) for name, path in FILES.items()},
        "commands": [
            "python -m experiments.tier3.validate_saturation",
            "python -m experiments.tier3.regenerate_summary",
            "python -m pytest tests/test_tier3_no_action_saturation.py -v",
            "python -m experiments.tier3.audit_tier3_freeze",
            "python -m experiments.tier3.preserve_and_promote",
            "python -m experiments.tier3.write_freeze_manifest",
        ],
    }

    OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print()
    print(f"Freeze manifest written to: {OUT}")


if __name__ == "__main__":
    main()
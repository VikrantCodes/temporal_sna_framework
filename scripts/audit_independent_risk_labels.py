#!/usr/bin/env python3
"""Validate a provenance-backed independent risk/impact label contract."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.research.independent_risk_label_contract import validate_independent_risk_label_contract


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", required=True)
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--output", default="research_runs/audit_reports/independent_risk_label_contract.json")
    args = parser.parse_args()
    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = ROOT / output
    try:
        report = validate_independent_risk_label_contract(args.labels_csv, args.manifest_json)
    except Exception as exc:
        report = {"schema_version": "independent_risk_label_contract_v1", "status": "BLOCKED_OR_INVALID", "error": f"{type(exc).__name__}: {exc}", "model_fit_performed": False, "scientific_performance_validated": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"INDEPENDENT RISK LABEL CONTRACT: {report['status']}")
    if report.get("error"):
        print(report["error"], file=sys.stderr)
    print(f"Report: {output}")
    return 0 if report["status"] == "CONTRACT_VALID_FOR_RISK_TRAINING" else 2

if __name__ == "__main__":
    raise SystemExit(main())

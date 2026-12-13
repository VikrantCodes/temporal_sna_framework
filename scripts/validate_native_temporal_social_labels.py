#!/usr/bin/env python3
"""Validate a provenance-backed, native/independently annotated temporal social-window label bundle."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from app.research.social_temporal_annotation_contract import validate_temporal_social_annotation_bundle

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", required=True)
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--output", default="research_runs/audit_reports/native_temporal_social_annotation_contract.json")
    args = parser.parse_args()
    out = Path(args.output).expanduser(); out = out if out.is_absolute() else ROOT / out
    try:
        report = validate_temporal_social_annotation_bundle(args.labels_csv, args.manifest_json)
    except Exception as exc:
        report = {"schema_version": "native_temporal_social_annotation_contract_v1", "status": "BLOCKED_OR_INVALID", "error": f"{type(exc).__name__}: {exc}", "model_fit_performed": False, "detection_performance_validated": False}
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    print(f"NATIVE TEMPORAL SOCIAL ANNOTATION: {report['status']}\nReport: {out}")
    return 0 if report.get("status") == "CONTRACT_VALID_REVIEW_REQUIRED" else 2
if __name__ == "__main__": raise SystemExit(main())

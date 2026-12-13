#!/usr/bin/env python3
"""Compare explicitly supplied frozen-baseline and research feature tables.

Use only tables produced from the same unchanged clean input and comparable
settings. This tool computes numeric parity; provenance remains a human-audited
claim and is not inferred from file names.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.research.representation_parity import compare_feature_csvs, write_parity_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-csv", required=True, help="Frozen-baseline feature CSV")
    parser.add_argument("--candidate-csv", required=True, help="Clean research-run core feature CSV")
    parser.add_argument("--output-dir", required=True, help="Directory for parity JSON and cell-level difference CSV")
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--rtol", type=float, default=1e-8)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report, details = compare_feature_csvs(
        args.reference_csv, args.candidate_csv, atol=args.atol, rtol=args.rtol
    )
    report["tool"] = "compare_research_representation.py"
    report["interpretation"] = (
        "numeric parity was computed; validate independently that the reference and candidate "
        "came from the same unchanged clean input and compatible settings"
    )
    write_parity_report(
        report,
        details,
        output / "representation_parity.json",
        output / "representation_parity_differences.csv",
    )
    print(json.dumps({
        "status": report.get("status"),
        "parity_passed": report.get("parity_passed"),
        "matched_window_count": report.get("matched_window_count"),
        "feature_count": report.get("feature_count"),
        "mismatch_cell_count": report.get("mismatch_cell_count"),
        "json": str(output / "representation_parity.json"),
        "differences_csv": str(output / "representation_parity_differences.csv"),
        "reference_provenance_verified": False,
    }, indent=2))
    return 0 if report.get("parity_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())

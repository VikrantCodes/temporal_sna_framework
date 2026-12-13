#!/usr/bin/env python3
"""Compare a research features.csv with a separately saved baseline feature CSV."""
from __future__ import annotations
import argparse

from app.research.representation_parity import compare_feature_csvs, write_parity_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-csv", required=True, help="independently saved frozen-baseline feature table")
    parser.add_argument("--candidate-csv", required=True, help="research run representation/features.csv")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--rtol", type=float, default=1e-8)
    args = parser.parse_args()
    report, details = compare_feature_csvs(args.reference_csv, args.candidate_csv, atol=args.atol, rtol=args.rtol)
    write_parity_report(report, details, args.output_json, args.output_csv)
    print(f"Representation parity: {report['status']}")
    print(f"Matched windows: {report.get('matched_window_count', 0)}; features: {report.get('feature_count', 0)}")
    print(f"Report: {args.output_json}")
    return 0 if report.get("parity_passed") else 2

if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Read-only summary of a mitigation comparison research run.

Usage:
    python analyze_mitigation_comparison.py research_runs/<run_id>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def main(run_dir: str) -> None:
    root = Path(run_dir)
    path = root / "mitigation_comparison" / "mitigation_comparison.csv"
    if not path.exists():
        raise SystemExit(f"Missing artifact: {path}")

    df = pd.read_csv(path)
    cf = df[df["cf_evaluated"].fillna(False).astype(bool)].copy()
    if cf.empty:
        print("No counterfactual evaluations found.")
        return

    cf["harm"] = pd.to_numeric(cf["reduction_pct"], errors="coerce") < 0

    cols = [
        "approach", "policy", "n", "accepted_rate",
        "mean_reduction_pct", "median_reduction_pct", "harm_rate",
    ]
    summary_path = root / "mitigation_comparison" / "mitigation_comparison_summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
    else:
        summary = (
            cf.groupby(["approach", "policy"], dropna=False)
            .agg(
                n=("window_id", "count"),
                accepted_rate=("accepted", "mean"),
                mean_reduction_pct=("reduction_pct", "mean"),
                median_reduction_pct=("reduction_pct", "median"),
                harm_rate=("harm", "mean"),
            )
            .reset_index()
        )

    print("== mitigation comparison ==")
    print(summary[cols].to_string(index=False))

    positive = cf[cf["label"] == 1]
    if not positive.empty:
        print("\n== anomalous windows by approach/policy ==")
        print(
            positive.groupby(["approach", "policy"], dropna=False)
            .agg(
                n=("window_id", "count"),
                accepted_rate=("accepted", "mean"),
                mean_reduction_pct=("reduction_pct", "mean"),
                median_reduction_pct=("reduction_pct", "median"),
                harm_rate=("harm", "mean"),
            )
            .reset_index()
            .to_string(index=False)
        )

    family_path = root / "mitigation_comparison" / "mitigation_comparison_family.csv"
    if family_path.exists():
        print("\n== anomalous windows by family ==")
        print(pd.read_csv(family_path).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

#!/usr/bin/env python3
"""Read-only summary of a multi-seed mitigation/agentic robustness suite.

Usage:
    python analyze_robustness.py research_runs/suite_<timestamp>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


def _show(path: Path, title: str) -> None:
    print(f"\n== {title} ==")
    if not path.exists():
        print("missing:", path.name)
        return
    df = pd.read_csv(path)
    if df.empty:
        print("empty")
        return
    print(df.to_string(index=False))


def main(run_dir: str) -> None:
    root = Path(run_dir)
    if not root.exists():
        raise SystemExit(f"Suite directory not found: {root}")

    summary_path = root / "suite_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        print("== suite ==")
        for key in (
            "suite_id",
            "protocol",
            "seeds",
            "n_success",
            "n_requested",
            "agentic_enabled",
            "mitigation_comparison_enabled",
            "paired_mitigation_integrity",
            "all_frozen_baseline_integrity_passed",
        ):
            print(f"{key}: {summary.get(key)}")

    _show(root / "mitigation_comparison_mean_std.csv", "mitigation mean/std across seeds")
    _show(root / "mitigation_family_mean_std.csv", "family mean/std across seeds")
    _show(root / "agentic_robustness_mean_std.csv", "agentic mean/std across seeds")
    _show(root / "test_metrics_mean_std.csv", "detector test metrics mean/std")

    print("\n== per-seed mitigation artifacts ==")
    path = root / "mitigation_comparison_all_seeds.csv"
    if path.exists():
        df = pd.read_csv(path)
        if not df.empty:
            checks = (
                df.groupby(["seed", "approach"])["window_id"]
                .nunique()
                .unstack(fill_value=0)
            )
            print(checks.to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

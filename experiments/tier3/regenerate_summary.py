#!/usr/bin/env python
"""
Regenerate mitigation_summary.csv from the corrected raw results.

Reads : mitigation_results_corrected.csv
Writes: mitigation_summary_corrected.csv

Matches the original column order, rounding, and semantics of
mitigation_summary.csv. Does NOT overwrite the original summary.
"""

from pathlib import Path
import pandas as pd


EXP_DIR = Path(
    r"C:\Users\tanay\temporal_sna_framework\experiments\results"
    r"\tier3_20260918_203702_bb1dc4\tier3"
)

RAW_IN = EXP_DIR / "mitigation_results_corrected.csv"
OUT = EXP_DIR / "mitigation_summary_corrected.csv"

BOOL_COLS = [
    "accepted",
    "cf_evaluated",
    "positive_reduction",
    "negative_reduction",
    "baseline_saturated",
    "counterfactual_saturated",
]

NUM_COLS = [
    "reduction_ratio",
    "intervention_cost",
    "mitigation_score",
    "baseline_score",
    "counterfactual_score",
]

COLUMN_ORDER = [
    "anomaly_type",
    "track",
    "action",
    "n_evaluations",
    "n_accepted",
    "acceptance_rate",
    "positive_reduction_rate",
    "negative_reduction_rate",
    "no_change_rate",
    "accepted_positive_rate",
    "mean_reduction_ratio",
    "median_reduction_ratio",
    "mean_intervention_cost",
    "mean_mitigation_score",
    "mean_baseline_score",
    "mean_counterfactual_score",
    "baseline_saturated_rate",
    "counterfactual_saturated_rate",
]

GROUP = ["anomaly_type", "track", "action"]


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return (
        s.astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes", "t"])
    )


def main() -> None:
    if not RAW_IN.exists():
        raise FileNotFoundError(RAW_IN)
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUT}")

    df = pd.read_csv(RAW_IN)

    for c in BOOL_COLS:
        if c in df.columns:
            df[c] = as_bool(df[c])

    for c in NUM_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    def aggregate(g: pd.DataFrame) -> pd.Series:
        n = len(g)
        n_acc = int(g["accepted"].sum())
        acc_pos = int((g["accepted"] & g["positive_reduction"]).sum())
        pos_rate = g["positive_reduction"].mean()
        neg_rate = g["negative_reduction"].mean()

        return pd.Series({
            "n_evaluations": n,
            "n_accepted": n_acc,
            "acceptance_rate": round(n_acc / n, 4) if n else 0.0,
            "positive_reduction_rate": round(pos_rate, 4),
            "negative_reduction_rate": round(neg_rate, 4),
            "no_change_rate": round(1.0 - pos_rate - neg_rate, 4),
            "accepted_positive_rate": (
                round(acc_pos / n_acc, 4) if n_acc else 0.0
            ),
            "mean_reduction_ratio": round(g["reduction_ratio"].mean(), 6),
            "median_reduction_ratio": round(g["reduction_ratio"].median(), 6),
            "mean_intervention_cost": round(g["intervention_cost"].mean(), 6),
            "mean_mitigation_score": round(g["mitigation_score"].mean(), 6),
            "mean_baseline_score": round(g["baseline_score"].mean(), 6),
            "mean_counterfactual_score": round(
                g["counterfactual_score"].mean(), 6
            ),
            "baseline_saturated_rate": round(
                g["baseline_saturated"].mean(), 4
            ),
            "counterfactual_saturated_rate": round(
                g["counterfactual_saturated"].mean(), 4
            ),
        })

    out = (
        df.groupby(GROUP, dropna=False)
        .apply(aggregate)
        .reset_index()
    )
    out = out[COLUMN_ORDER]
    out.to_csv(OUT, index=False)

    no = out[out["action"] == "NO_ACTION"]
    bad = no[
        no["baseline_saturated_rate"]
        != no["counterfactual_saturated_rate"]
    ]

    print(f"Wrote                     : {OUT}")
    print(f"Rows                      : {len(out)}")
    print(f"NO_ACTION groups          : {len(no)}")
    print(f"NO_ACTION sat mismatches  : {len(bad)}")


if __name__ == "__main__":
    main()
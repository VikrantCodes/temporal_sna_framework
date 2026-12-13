#!/usr/bin/env python
"""
Validate Tier 3 NO_ACTION saturation invariants from raw mitigation_results.csv
and recalculate mitigation_summary.csv saturation columns.

This script DOES NOT overwrite the original mitigation_summary.csv.

Expected raw file:
  experiments/results/tier3_20260918_203702_bb1dc4/tier3/mitigation_results.csv
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
EXP_DIR = Path(
    r"C:\Users\tanay\temporal_sna_framework\experiments\results\tier3_20260918_203702_bb1dc4\tier3"
)

RAW_CSV = EXP_DIR / "mitigation_results_corrected.csv"
SUMMARY_CSV = EXP_DIR / "mitigation_summary.csv"

OUT_VALIDATION = EXP_DIR / "saturation_validation.json"
OUT_RECALC_SUMMARY = EXP_DIR / "mitigation_summary_recalculated.csv"
OUT_RISK_ACTION = EXP_DIR / "risk_level_action_summary_excluding_no_action.csv"
OUT_ACTION_SUMMARY = EXP_DIR / "action_summary_excluding_no_action.csv"
OUT_SUMMARY_COMPARE = EXP_DIR / "no_action_saturation_summary_comparison.csv"
OUT_BAD_ROWS = EXP_DIR / "no_action_saturation_mismatches.csv"


BOOL_COLS = [
    "accepted",
    "cf_evaluated",
    "positive_reduction",
    "negative_reduction",
    "baseline_saturated",
    "counterfactual_saturated",
]

NUM_COLS = [
    "baseline_score",
    "counterfactual_score",
    "reduction",
    "reduction_ratio",
    "reduction_pct",
    "edges_removed",
    "edges_reweighted",
    "edges_affected",
    "total_edges",
    "intervention_cost",
    "mitigation_score",
]


def as_bool(series: pd.Series) -> pd.Series:
    """Robust bool parsing for CSV-loaded columns."""
    if series.dtype == bool:
        return series
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "t"])
    )


def main() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Missing raw file: {RAW_CSV}")

    df = pd.read_csv(RAW_CSV)

    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = as_bool(df[col])

    for col in NUM_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # -----------------------------------------------------------------
    # 1. Validate NO_ACTION invariants in raw rows
    # -----------------------------------------------------------------
    no = df[df["action"].eq("NO_ACTION")].copy()

    checks = {
        "n_no_action_rows": int(len(no)),
        "n_no_action_sat_equal": int(
            (no["baseline_saturated"] == no["counterfactual_saturated"]).sum()
        ),
        "n_no_action_sat_mismatch": int(
            (no["baseline_saturated"] != no["counterfactual_saturated"]).sum()
        ),
        "n_no_action_score_equal": int(
            np.isclose(no["baseline_score"], no["counterfactual_score"]).sum()
        ),
        "n_no_action_reduction_zero": int(
            np.isclose(no["reduction"], 0.0, atol=1e-12).sum()
        ),
        "n_no_action_reduction_ratio_zero": int(
            np.isclose(no["reduction_ratio"], 0.0, atol=1e-12).sum()
        ),
        "n_no_action_cost_zero": int(
            np.isclose(no["intervention_cost"], 0.0, atol=1e-12).sum()
        ),
        "n_no_action_mitigation_zero": int(
            np.isclose(no["mitigation_score"], 0.0, atol=1e-12).sum()
        ),
        "n_no_action_accepted_true": int(no["accepted"].sum()),
        "n_no_action_cf_evaluated_false": int((~no["cf_evaluated"]).sum()),
    }

    bad_sat = no[no["baseline_saturated"] != no["counterfactual_saturated"]]
    if len(bad_sat):
        bad_sat.to_csv(OUT_BAD_ROWS, index=False)

    # -----------------------------------------------------------------
    # 2. Recalculate grouped summary from raw rows
    # -----------------------------------------------------------------
    group_cols = ["anomaly_type", "track", "action"]

    grouped = df.groupby(group_cols, dropna=False)

    recalc = grouped.agg(
        n_evaluations=("run_id", "size"),
        n_accepted=("accepted", "sum"),
        mean_reduction_ratio=("reduction_ratio", "mean"),
        median_reduction_ratio=("reduction_ratio", "median"),
        mean_intervention_cost=("intervention_cost", "mean"),
        mean_mitigation_score=("mitigation_score", "mean"),
        mean_baseline_score=("baseline_score", "mean"),
        mean_counterfactual_score=("counterfactual_score", "mean"),
        baseline_saturated_rate=("baseline_saturated", "mean"),
        counterfactual_saturated_rate=("counterfactual_saturated", "mean"),
        positive_reduction_rate=("positive_reduction", "mean"),
        negative_reduction_rate=("negative_reduction", "mean"),
    ).reset_index()

    recalc["no_change_rate"] = (
        1.0
        - recalc["positive_reduction_rate"]
        - recalc["negative_reduction_rate"]
    )

    recalc["acceptance_rate"] = (
        recalc["n_accepted"] / recalc["n_evaluations"]
    )

    tmp = df.assign(
        _accepted_positive=(df["accepted"] & df["positive_reduction"]).astype(int)
    )
    accepted_positive = (
        tmp.groupby(group_cols, dropna=False)["_accepted_positive"]
        .sum()
        .reset_index()
    )

    recalc = recalc.merge(accepted_positive, on=group_cols, how="left")

    recalc["accepted_positive_rate"] = np.where(
        recalc["n_accepted"] > 0,
        recalc["_accepted_positive"] / recalc["n_accepted"],
        0.0,
    )

    recalc = recalc.drop(columns=["_accepted_positive"])

    original_order = [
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

    recalc = recalc[original_order]
    recalc.to_csv(OUT_RECALC_SUMMARY, index=False)

    # -----------------------------------------------------------------
    # 3. Check recalculated NO_ACTION saturation-rate equality
    # -----------------------------------------------------------------
    recalc_no = recalc[recalc["action"].eq("NO_ACTION")].copy()
    recalc_no_bad = recalc_no[
        ~np.isclose(
            recalc_no["baseline_saturated_rate"],
            recalc_no["counterfactual_saturated_rate"],
        )
    ]

    # -----------------------------------------------------------------
    # 4. Compare with existing summary if available
    # -----------------------------------------------------------------
    comparison = {}

    if SUMMARY_CSV.exists():
        old = pd.read_csv(SUMMARY_CSV)

        key = ["anomaly_type", "track", "action"]

        old_no = old[old["action"].eq("NO_ACTION")][
            key
            + [
                "baseline_saturated_rate",
                "counterfactual_saturated_rate",
            ]
        ]

        new_no = recalc_no[
            key
            + [
                "baseline_saturated_rate",
                "counterfactual_saturated_rate",
            ]
        ]

        merged = old_no.merge(
            new_no,
            on=key,
            suffixes=("_old", "_new"),
            how="outer",
        )

        merged["baseline_sat_rate_diff"] = (
            merged["baseline_saturated_rate_new"]
            - merged["baseline_saturated_rate_old"]
        )

        merged["counterfactual_sat_rate_diff"] = (
            merged["counterfactual_saturated_rate_new"]
            - merged["counterfactual_saturated_rate_old"]
        )

        merged.to_csv(OUT_SUMMARY_COMPARE, index=False)

        comparison = {
            "n_no_action_groups_old": int(len(old_no)),
            "n_no_action_groups_new": int(len(new_no)),
            "max_abs_baseline_sat_rate_diff": float(
                np.nanmax(np.abs(merged["baseline_sat_rate_diff"]))
            )
            if len(merged)
            else None,
            "max_abs_counterfactual_sat_rate_diff": float(
                np.nanmax(np.abs(merged["counterfactual_sat_rate_diff"]))
            )
            if len(merged)
            else None,
        }

    # -----------------------------------------------------------------
    # 5. Risk-level x action summary excluding NO_ACTION
    # -----------------------------------------------------------------
    interventions = df[~df["action"].eq("NO_ACTION")].copy()

    risk_action = (
        interventions.groupby(["risk_level", "action"], dropna=False)
        .agg(
            n_evaluations=("run_id", "size"),
            n_accepted=("accepted", "sum"),
            mean_reduction_ratio=("reduction_ratio", "mean"),
            median_reduction_ratio=("reduction_ratio", "median"),
            mean_intervention_cost=("intervention_cost", "mean"),
            mean_mitigation_score=("mitigation_score", "mean"),
            mean_baseline_score=("baseline_score", "mean"),
            mean_counterfactual_score=("counterfactual_score", "mean"),
            baseline_saturated_rate=("baseline_saturated", "mean"),
            counterfactual_saturated_rate=("counterfactual_saturated", "mean"),
            positive_reduction_rate=("positive_reduction", "mean"),
            negative_reduction_rate=("negative_reduction", "mean"),
        )
        .reset_index()
    )

    risk_action["no_change_rate"] = (
        1.0
        - risk_action["positive_reduction_rate"]
        - risk_action["negative_reduction_rate"]
    )

    risk_action["acceptance_rate"] = (
        risk_action["n_accepted"] / risk_action["n_evaluations"]
    )

    risk_action.to_csv(OUT_RISK_ACTION, index=False)

    # -----------------------------------------------------------------
    # 6. Overall action summary excluding NO_ACTION
    # -----------------------------------------------------------------
    action_summary = (
        interventions.groupby("action", dropna=False)
        .agg(
            n_evaluations=("run_id", "size"),
            n_accepted=("accepted", "sum"),
            mean_reduction_ratio=("reduction_ratio", "mean"),
            median_reduction_ratio=("reduction_ratio", "median"),
            mean_intervention_cost=("intervention_cost", "mean"),
            mean_mitigation_score=("mitigation_score", "mean"),
            positive_reduction_rate=("positive_reduction", "mean"),
            negative_reduction_rate=("negative_reduction", "mean"),
            baseline_saturated_rate=("baseline_saturated", "mean"),
            counterfactual_saturated_rate=("counterfactual_saturated", "mean"),
        )
        .reset_index()
    )

    action_summary["no_change_rate"] = (
        1.0
        - action_summary["positive_reduction_rate"]
        - action_summary["negative_reduction_rate"]
    )

    action_summary["acceptance_rate"] = (
        action_summary["n_accepted"] / action_summary["n_evaluations"]
    )

    action_summary.to_csv(OUT_ACTION_SUMMARY, index=False)

    # -----------------------------------------------------------------
    # 7. Write validation JSON
    # -----------------------------------------------------------------
    validation = {
        "raw_csv": str(RAW_CSV),
        "summary_csv": str(SUMMARY_CSV),
        "checks": checks,
        "no_action_saturation_mismatch_rows": int(len(bad_sat)),
        "recalc_no_action_sat_rate_mismatch_groups": int(len(recalc_no_bad)),
        "comparison_to_existing_summary": comparison,
        "outputs": {
            "recalculated_summary": str(OUT_RECALC_SUMMARY),
            "risk_action_excluding_no_action": str(OUT_RISK_ACTION),
            "action_summary_excluding_no_action": str(OUT_ACTION_SUMMARY),
            "summary_comparison": str(OUT_SUMMARY_COMPARE),
            "bad_rows": str(OUT_BAD_ROWS),
        },
    }

    OUT_VALIDATION.write_text(
        json.dumps(validation, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(validation, indent=2))

    if len(bad_sat) or len(recalc_no_bad):
        print(
            "\nWARNING: NO_ACTION saturation invariant mismatch found. "
            "Do not freeze Tier 3 yet."
        )
    else:
        print(
            "\nOK: NO_ACTION saturation invariant holds in raw rows "
            "and recalculated summary."
        )


if __name__ == "__main__":
    main()
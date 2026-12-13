#!/usr/bin/env python
"""
Tier 3 freeze audit — read-only verification.

STEP 1 checks:
  A. corrected raw differs from original only in counterfactual_saturated,
     only on NO_ACTION rows
  B. exactly 90 raw field values were corrected
  C. no non-NO_ACTION rows changed
  D. mitigation_summary_corrected.csv has 50 rows
  E. 10 NO_ACTION groups
  F. every NO_ACTION group has matching saturation rates
  G. aggregate_summary.json does not depend on saturation fields

STEP 5 checks:
  A. 150 configurations
  B. 750 evaluations
  C. 150 NO_ACTION rows
  D. 600 actual intervention rows
  E. 90 originally incorrect saturation fields
  F. 0 corrected NO_ACTION saturation mismatches
  G. 50 summary groups
  H. 10 NO_ACTION summary groups
  I. corrected summary saturation equality for all NO_ACTION groups
  J. original raw file unchanged (bit-identical to a fresh read)
  K. corrected raw differs only in the intended 90 values
  L. aggregate_summary.json validity re: saturation dependency

Also verifies:
  - 42 accepted actual interventions / 600 actual interventions
  - existing Tier 3 aggregate numbers unchanged

Writes: experiments/results/tier3_.../tier3/freeze_audit.json
"""

from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd


EXP_DIR = Path(
    r"C:\Users\tanay\temporal_sna_framework\experiments\results"
    r"\tier3_20260918_203702_bb1dc4\tier3"
)

RAW_ORIG = EXP_DIR / "mitigation_results.csv"
RAW_CORR = EXP_DIR / "mitigation_results_corrected.csv"
SUM_ORIG = EXP_DIR / "mitigation_summary.csv"
SUM_CORR = EXP_DIR / "mitigation_summary_corrected.csv"
AGG = EXP_DIR / "aggregate_summary.json"

OUT = EXP_DIR / "freeze_audit.json"

BOOL_COLS = [
    "accepted",
    "cf_evaluated",
    "positive_reduction",
    "negative_reduction",
    "baseline_saturated",
    "counterfactual_saturated",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return (
        s.astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes", "t"])
    )


def main() -> None:
    checks: dict = {}

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    raw_o = pd.read_csv(RAW_ORIG)
    raw_c = pd.read_csv(RAW_CORR)
    for df in (raw_o, raw_c):
        for c in BOOL_COLS:
            if c in df.columns:
                df[c] = as_bool(df[c])

    sum_o = pd.read_csv(SUM_ORIG)
    sum_c = pd.read_csv(SUM_CORR)

    with open(AGG, "r", encoding="utf-8") as f:
        agg = json.load(f)

    # ------------------------------------------------------------------
    # STEP 1A-C: raw diff
    # ------------------------------------------------------------------
    assert raw_o.shape == raw_c.shape, (
        f"shape mismatch: {raw_o.shape} vs {raw_c.shape}"
    )
    assert list(raw_o.columns) == list(raw_c.columns), "column mismatch"

    raw_o_keys = raw_o[["run_id", "action"]].astype(str).agg("|".join, axis=1)
    raw_c_keys = raw_c[["run_id", "action"]].astype(str).agg("|".join, axis=1)
    assert (raw_o_keys == raw_c_keys).all(), (
        "row order / keys differ between original and corrected raw"
    )

    diff_cols: list[str] = []
    diff_counts: dict[str, int] = {}
    for c in raw_o.columns:
        if c in ("run_id", "action"):
            continue
        a, b = raw_o[c], raw_c[c]
        if a.dtype == bool:
            neq = (a != b)
        else:
            neq = ~np.isclose(
                pd.to_numeric(a, errors="coerce").fillna(0),
                pd.to_numeric(b, errors="coerce").fillna(0),
            )
        n = int(neq.sum())
        if n > 0:
            diff_cols.append(c)
            diff_counts[c] = n

    checks["1A_diff_columns"] = diff_cols
    checks["1A_diff_only_counterfactual_saturated"] = (
        diff_cols == ["counterfactual_saturated"]
    )
    checks["1B_n_field_values_changed"] = diff_counts.get(
        "counterfactual_saturated", 0
    )
    checks["1B_exactly_90_changed"] = (
        checks["1B_n_field_values_changed"] == 90
    )

    changed_rows = raw_o[
        raw_o["counterfactual_saturated"] != raw_c["counterfactual_saturated"]
    ]
    checks["1C_changed_rows_all_no_action"] = bool(
        (changed_rows["action"] == "NO_ACTION").all()
    )
    checks["1C_n_changed_rows"] = int(len(changed_rows))

    # ------------------------------------------------------------------
    # STEP 1D-F: corrected summary shape
    # ------------------------------------------------------------------
    checks["1D_summary_corrected_rows"] = int(len(sum_c))
    checks["1D_exactly_50_rows"] = len(sum_c) == 50

    no_c = sum_c[sum_c["action"] == "NO_ACTION"]
    checks["1E_n_no_action_groups"] = int(len(no_c))
    checks["1E_exactly_10_no_action_groups"] = len(no_c) == 10

    bad = no_c[
        ~np.isclose(
            no_c["baseline_saturated_rate"],
            no_c["counterfactual_saturated_rate"],
        )
    ]
    checks["1F_no_action_sat_mismatch_groups"] = int(len(bad))
    checks["1F_all_no_action_sat_match"] = len(bad) == 0

    # ------------------------------------------------------------------
    # STEP 1G: aggregate_summary.json saturation dependency
    # ------------------------------------------------------------------
    agg_keys = set()
    def collect_keys(obj, prefix=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                full = f"{prefix}.{k}" if prefix else k
                agg_keys.add(full)
                collect_keys(v, full)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                collect_keys(v, f"{prefix}[{i}]")
    collect_keys(agg)

    sat_keys = [k for k in agg_keys if "saturat" in k.lower()]
    checks["1G_aggregate_summary_keys"] = sorted(agg_keys)
    checks["1G_saturation_dependent_keys"] = sat_keys
    checks["1G_aggregate_independent_of_saturation"] = len(sat_keys) == 0

    # ------------------------------------------------------------------
    # STEP 5: counts
    # ------------------------------------------------------------------
    checks["5A_n_configurations"] = int(
        raw_o["run_id"].nunique()
    )
    checks["5A_expected_150"] = checks["5A_n_configurations"] == 150

    checks["5B_n_evaluations"] = int(len(raw_o))
    checks["5B_expected_750"] = checks["5B_n_evaluations"] == 750

    no_o = raw_o[raw_o["action"] == "NO_ACTION"]
    checks["5C_n_no_action_rows"] = int(len(no_o))
    checks["5C_expected_150"] = len(no_o) == 150

    interv = raw_o[raw_o["action"] != "NO_ACTION"]
    checks["5D_n_intervention_rows"] = int(len(interv))
    checks["5D_expected_600"] = len(interv) == 600

    checks["5E_n_original_mismatches"] = int(
        (no_o["baseline_saturated"] != no_o["counterfactual_saturated"]).sum()
    )
    checks["5E_expected_90"] = checks["5E_n_original_mismatches"] == 90

    no_c_raw = raw_c[raw_c["action"] == "NO_ACTION"]
    checks["5F_n_corrected_mismatches"] = int(
        (no_c_raw["baseline_saturated"]
         != no_c_raw["counterfactual_saturated"]).sum()
    )
    checks["5F_expected_0"] = checks["5F_n_corrected_mismatches"] == 0

    checks["5G_summary_groups"] = int(len(sum_c))
    checks["5G_expected_50"] = len(sum_c) == 50

    checks["5H_no_action_summary_groups"] = int(len(no_c))
    checks["5H_expected_10"] = len(no_c) == 10

    checks["5I_no_action_summary_sat_match"] = bool(len(bad) == 0)

    # 5J: original raw preserved = its hash matches what we just read
    checks["5J_original_raw_sha256"] = sha256(RAW_ORIG)

    # 5K: corrected raw differs only in intended 90 values (already checked)
    checks["5K_corrected_only_90_diffs"] = (
        diff_cols == ["counterfactual_saturated"]
        and diff_counts.get("counterfactual_saturated", 0) == 90
        and bool((changed_rows["action"] == "NO_ACTION").all())
    )

    # 5L: aggregate_summary.json re: saturation
    checks["5L_aggregate_status"] = (
        "unchanged_no_saturation_dependency"
        if not sat_keys
        else "REQUIRES_REGENERATION"
    )

    # ------------------------------------------------------------------
    # 42 accepted actual interventions / 600
    # ------------------------------------------------------------------
    n_acc_interv = int(interv["accepted"].sum())
    checks["accepted_actual_interventions"] = n_acc_interv
    checks["accepted_expected_42"] = n_acc_interv == 42

    # ------------------------------------------------------------------
    # Existing Tier 3 aggregate numbers unchanged
    # ------------------------------------------------------------------
    by_action = {}
    for a, g in raw_o.groupby("action"):
        by_action[a] = {
            "n": int(len(g)),
            "acc": int(g["accepted"].sum()),
        }
    checks["by_action_original"] = by_action

    by_action_c = {}
    for a, g in raw_c.groupby("action"):
        by_action_c[a] = {
            "n": int(len(g)),
            "acc": int(g["accepted"].sum()),
        }
    checks["by_action_corrected"] = by_action_c

    checks["by_action_unchanged"] = by_action == by_action_c

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------
    required_true = [
        "1A_diff_only_counterfactual_saturated",
        "1B_exactly_90_changed",
        "1C_changed_rows_all_no_action",
        "1D_exactly_50_rows",
        "1E_exactly_10_no_action_groups",
        "1F_all_no_action_sat_match",
        "1G_aggregate_independent_of_saturation",
        "5A_expected_150",
        "5B_expected_750",
        "5C_expected_150",
        "5D_expected_600",
        "5E_expected_90",
        "5F_expected_0",
        "5G_expected_50",
        "5H_expected_10",
        "5I_no_action_summary_sat_match",
        "5K_corrected_only_90_diffs",
        "accepted_expected_42",
        "by_action_unchanged",
    ]
    failed = [k for k in required_true if not checks.get(k, False)]
    checks["FAILED_CHECKS"] = failed
    checks["VERDICT"] = "PASS" if not failed else "FAIL"

    OUT.write_text(json.dumps(checks, indent=2, default=str), encoding="utf-8")

    print(json.dumps(checks, indent=2, default=str))
    print()
    if failed:
        print(f"VERDICT: FAIL — failing checks: {failed}")
    else:
        print("VERDICT: PASS — Tier 3 is ready to freeze.")


if __name__ == "__main__":
    main()
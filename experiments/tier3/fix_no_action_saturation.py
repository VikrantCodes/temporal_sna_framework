#!/usr/bin/env python
"""
One-off correction for the Tier 3 saturation-field bug.

Reads the existing raw Tier 3 results, sets
    counterfactual_saturated := baseline_saturated
on NO_ACTION rows only, and writes a new CSV.

Does NOT overwrite the original file.
Does NOT modify any other column.
"""

from pathlib import Path
import pandas as pd


EXP_DIR = Path(
    r"C:\Users\tanay\temporal_sna_framework\experiments\results"
    r"\tier3_20260918_203702_bb1dc4\tier3"
)

RAW_IN = EXP_DIR / "mitigation_results.csv"
RAW_OUT = EXP_DIR / "mitigation_results_corrected.csv"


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
    if RAW_OUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {RAW_OUT}"
        )

    df = pd.read_csv(RAW_IN)

    for col in ("baseline_saturated", "counterfactual_saturated"):
        if col not in df.columns:
            raise KeyError(f"Missing column: {col}")
        df[col] = as_bool(df[col])

    mask = df["action"].eq("NO_ACTION")
    n_no_action = int(mask.sum())
    n_before = int(
        (df.loc[mask, "baseline_saturated"]
         != df.loc[mask, "counterfactual_saturated"]).sum()
    )

    df.loc[mask, "counterfactual_saturated"] = df.loc[mask, "baseline_saturated"]

    n_after = int(
        (df.loc[mask, "baseline_saturated"]
         != df.loc[mask, "counterfactual_saturated"]).sum()
    )

    df.to_csv(RAW_OUT, index=False)

    print(f"Wrote           : {RAW_OUT}")
    print(f"NO_ACTION rows  : {n_no_action}")
    print(f"Mismatch before : {n_before}")
    print(f"Mismatch after  : {n_after}")


if __name__ == "__main__":
    main()
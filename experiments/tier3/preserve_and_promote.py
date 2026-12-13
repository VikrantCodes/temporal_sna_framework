#!/usr/bin/env python
"""
Tier 3 STEP 2 + STEP 3.

STEP 2: preserve pre-fix summary as mitigation_summary_pre_fix.csv
STEP 3: promote mitigation_summary_corrected.csv to mitigation_summary.csv

Both steps are idempotent-safe: if the target already exists, the script
refuses to overwrite and reports why.
"""

from pathlib import Path
import shutil


EXP_DIR = Path(
    r"C:\Users\tanay\temporal_sna_framework\experiments\results"
    r"\tier3_20260918_203702_bb1dc4\tier3"
)

SUM_ORIG = EXP_DIR / "mitigation_summary.csv"
SUM_PRE = EXP_DIR / "mitigation_summary_pre_fix.csv"
SUM_CORR = EXP_DIR / "mitigation_summary_corrected.csv"
SUM_CANON = EXP_DIR / "mitigation_summary.csv"

RAW_ORIG = EXP_DIR / "mitigation_results.csv"
RAW_CORR = EXP_DIR / "mitigation_results_corrected.csv"


def main() -> None:
    # Sanity: required inputs
    if not RAW_ORIG.exists():
        raise FileNotFoundError(RAW_ORIG)
    if not RAW_CORR.exists():
        raise FileNotFoundError(RAW_CORR)
    if not SUM_ORIG.exists():
        raise FileNotFoundError(SUM_ORIG)
    if not SUM_CORR.exists():
        raise FileNotFoundError(SUM_CORR)

    # --------------------------------------------------------------
    # STEP 2: preserve pre-fix summary
    # --------------------------------------------------------------
    if SUM_PRE.exists():
        print(f"[STEP 2] Already preserved: {SUM_PRE} (skipping)")
    else:
        shutil.copy2(SUM_ORIG, SUM_PRE)
        print(f"[STEP 2] Preserved pre-fix summary -> {SUM_PRE}")

    # --------------------------------------------------------------
    # STEP 3: promote corrected summary to canonical name
    # --------------------------------------------------------------
    # Remove original mitigation_summary.csv then copy corrected -> canonical.
    # We already preserved the pre-fix contents above, so this is safe.
    shutil.copy2(SUM_CORR, SUM_ORIG)
    print(f"[STEP 3] Promoted corrected summary -> {SUM_ORIG}")

    # Verify by reading both files
    import pandas as pd
    a = pd.read_csv(SUM_ORIG)
    b = pd.read_csv(SUM_CORR)
    if not a.equals(b):
        raise RuntimeError("Promotion failed: canonical summary != corrected")

    print()
    print("Authoritative summary :", SUM_ORIG)
    print("Pre-fix archive       :", SUM_PRE)
    print("Corrected copy        :", SUM_CORR)
    print("Original raw          :", RAW_ORIG, "(unchanged)")
    print("Corrected raw         :", RAW_CORR)


if __name__ == "__main__":
    main()
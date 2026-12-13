#!/usr/bin/env python
"""
Regression test for the Tier 3 NO_ACTION saturation-field bug.

Test 1: corrected raw file satisfies all NO_ACTION invariants.
Test 2: original raw file fails the saturation invariant (proves bug).
Test 3: corrected summary has matching NO_ACTION saturation rates.
"""

from pathlib import Path
import pandas as pd
import pytest


# Resolve data relative to this test file, not to one developer's machine.
# tests/test_tier3_no_action_saturation.py -> repository root is parents[1].
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "results"
    / "tier3_20260918_203702_bb1dc4"
    / "tier3"
)

RAW_CORRECTED = EXP_DIR / "mitigation_results_corrected.csv"
RAW_ORIGINAL = EXP_DIR / "mitigation_results.csv"
SUMMARY_CORRECTED = EXP_DIR / "mitigation_summary_corrected.csv"


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        pytest.skip(f"missing file: {path}")
    df = pd.read_csv(path)
    for c in (
        "accepted",
        "cf_evaluated",
        "positive_reduction",
        "negative_reduction",
        "baseline_saturated",
        "counterfactual_saturated",
    ):
        if c in df.columns:
            df[c] = (
                df[c].astype(str).str.strip().str.lower()
                .isin(["true", "1", "yes", "t"])
            )
    return df


def test_corrected_raw_no_action_invariants():
    df = _load(RAW_CORRECTED)
    no = df[df["action"] == "NO_ACTION"]

    assert len(no) == 150

    assert (no["baseline_saturated"] == no["counterfactual_saturated"]).all()
    assert (no["baseline_score"] == no["counterfactual_score"]).all()
    assert (no["reduction"] == 0.0).all()
    assert (no["reduction_ratio"] == 0.0).all()
    assert (no["intervention_cost"] == 0.0).all()
    assert (no["mitigation_score"] == 0.0).all()
    assert no["accepted"].all()
    assert (~no["cf_evaluated"]).all()


def test_original_raw_had_no_action_saturation_bug():
    df = _load(RAW_ORIGINAL)
    no = df[df["action"] == "NO_ACTION"]

    mismatch = (
        no["baseline_saturated"] != no["counterfactual_saturated"]
    )
    n_mismatch = int(mismatch.sum())

    assert n_mismatch == 90, (
        f"expected 90 pre-fix NO_ACTION saturation mismatches, "
        f"got {n_mismatch}. If this changed, re-audit the original "
        f"raw file before trusting the fix."
    )


def test_corrected_summary_no_action_saturation_rates_match():
    df = pd.read_csv(SUMMARY_CORRECTED)
    no = df[df["action"] == "NO_ACTION"]

    assert len(no) == 10

    bad = no[
        no["baseline_saturated_rate"]
        != no["counterfactual_saturated_rate"]
    ]
    assert len(bad) == 0, bad.to_string()
from __future__ import annotations

import pandas as pd

from app.research.robustness import ResearchSeedSuite


def test_seed_suite_requires_unique_seeds():
    try:
        ResearchSeedSuite({}, [42, 42])
    except ValueError as exc:
        assert "unique" in str(exc).lower()
    else:
        raise AssertionError("Duplicate seeds should be rejected")


def test_seed_suite_aggregates_by_seed_before_cross_seed_mean():
    frame = pd.DataFrame(
        {
            "seed": [42, 42, 142, 142],
            "approach": ["lm_selected"] * 4,
            "policy": ["NODE_ACTIVITY_THROTTLING"] * 4,
            "window_id": [1, 2, 1, 2],
            "accepted": [True, False, True, True],
            "reduction_pct": [10.0, -10.0, 20.0, 20.0],
            "intervention_cost": [1.0, 1.0, 1.0, 1.0],
            "cf_evaluated": [True] * 4,
        }
    )
    out = ResearchSeedSuite._aggregate_by_seed(frame, ["approach", "policy"])
    row = out.iloc[0]
    assert row["n_seeds"] == 2
    # Per-seed means: seed 42 -> 0, seed 142 -> 20; cross-seed mean -> 10.
    assert abs(row["mean_reduction_pct_mean"] - 10.0) < 1e-9
    assert abs(row["mean_reduction_pct_std"] - 14.1421356237) < 1e-6


def test_validate_mitigation_pairing():
    frame = pd.DataFrame(
        {
            "window_id": [1, 2, 1, 2, 1, 2],
            "approach": [
                "deterministic_fallback",
                "deterministic_fallback",
                "fixed_policy",
                "fixed_policy",
                "lm_selected",
                "lm_selected",
            ],
            "policy": [
                "traditional_fallback_policy",
                "traditional_fallback_policy",
                "fixed_throttle_5",
                "fixed_throttle_5",
                "NODE_ACTIVITY_THROTTLING",
                "NODE_ACTIVITY_THROTTLING",
            ],
            "cf_evaluated": [False, False, True, True, True, True],
        }
    )
    result = ResearchSeedSuite._validate_mitigation_pairing(frame, expected_sample_size=2)
    assert result["ok"] is True

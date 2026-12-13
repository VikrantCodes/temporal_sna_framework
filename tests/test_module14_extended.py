"""
Module 14 Extended Verification
===============================
    python -m tests.test_module14_extended
"""

import logging
import sys

import yaml

from experiments.injector import Injector, InjectionSpec
from app.ingestion import get_adapter


logging.basicConfig(level=logging.WARNING)


def main() -> int:
    with open("app/config/settings.yaml", "r") as f:
        base = yaml.safe_load(f)

    base["dataset"]["mode"] = "sample"
    base["dataset"]["sample"]["max_events"] = 5000

    adapter = get_adapter(base["dataset"]["adapter"], base["dataset"])
    adapter.load()
    base_events = list(adapter.iter_events())
    print(f"Loaded {len(base_events)} base events")

    # Use keyword arguments — no positional confusion
    specs = [
        InjectionSpec(
            anomaly_type="NODE_ACTIVITY_BURST",
            target_window=30,
            severity="medium",
            seed=101,
        ),
        InjectionSpec(
            anomaly_type="EDGE_BURST",
            target_window=40,
            severity="medium",
            seed=201,
        ),
        InjectionSpec(
            anomaly_type="COORDINATED_GROUP",
            target_window=50,
            severity="medium",
            seed=301,
        ),
        InjectionSpec(
            anomaly_type="COMMUNITY_PERTURBATION",
            target_window=60,
            severity="medium",
            mode="densify",
            seed=401,
        ),
        InjectionSpec(
            anomaly_type="TEMPORAL_DRIFT",
            target_window=70,
            severity="medium",
            seed=501,
        ),
        InjectionSpec(
            anomaly_type="NETWORK_STRUCTURAL_CHANGE",
            target_window=100,
            severity="medium",
            mode="hub",
            seed=601,
        ),
    ]

    inj = Injector(window_minutes=15, warmup_windows=22, seed=42)
    injected, records = inj.inject(base_events, specs)

    assert len(records) == 6, f"Expected 6 records, got {len(records)}"
    print(f"✅ Injected {len(records)} anomalies")

    # Chronological order preserved
    ts = [e.timestamp for e in injected]
    assert ts == sorted(ts), "Temporal order broken"
    print("✅ Temporal order preserved")

    # Original data unchanged
    orig_ids = {e.event_id for e in base_events}
    inj_orig_ids = {e.event_id for e in injected if not e.metadata.get("synthetic")}
    assert orig_ids == inj_orig_ids, "Original events modified!"
    print("✅ Original events preserved")

    # Temporal drift spans multiple windows
    drift = next(r for r in records if r.anomaly_type == "TEMPORAL_DRIFT")
    assert drift.end_window > drift.start_window, "Drift doesn't span windows"
    print(f"✅ Drift spans windows {drift.start_window}–{drift.end_window}")

    # All records have ground truth
    for r in records:
        assert r.ground_truth_label == 1
        assert r.n_events_injected > 0 or r.n_baseline_events_removed > 0
    print("✅ All records have valid ground truth")

    # Summary table
    print()
    print("-" * 100)
    print(f"{'id':10s} | {'type':28s} | {'win':>5s} | {'span':>5s} | "
          f"{'nodes':>5s} | {'events':>6s}")
    print("-" * 100)
    for r in records:
        span = r.end_window - r.start_window + 1
        print(f"{r.injection_id:10s} | "
              f"{r.anomaly_type:28s} | "
              f"{r.start_window:>5d} | "
              f"{span:>5d} | "
              f"{len(r.affected_nodes):>5d} | "
              f"{r.n_events_injected:>6d}")
    print("-" * 100)

    print()
    print("✅ MODULE 14 EXTENDED VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
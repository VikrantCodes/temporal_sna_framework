"""
Severity Calibration + Volume-Preserving Validation
===================================================
Injects all 6 anomaly types at MEDIUM severity, then re-runs with
preserve_volume=True for the 3 applicable types.

Reports per-injection:
    - events added / removed
    - volume_change_ratio
    - intended structural change confirmation

Run:
    python -m experiments.run_validation_calibrated
"""

from __future__ import annotations

import logging
import sys
from collections import defaultdict
from datetime import datetime

import yaml

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine
from experiments.realistic_injector import RealisticTemporalInjector as Injector
from experiments.injector import InjectionSpec


logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("calib")


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------
def count_events_in_window(events, start_iso, end_iso, only_synthetic=None):
    start = datetime.fromisoformat(start_iso)
    end = datetime.fromisoformat(end_iso)
    n = 0
    for e in events:
        if start <= e.timestamp < end:
            if only_synthetic is None:
                n += 1
            elif only_synthetic is True and e.metadata.get("synthetic"):
                n += 1
            elif only_synthetic is False and not e.metadata.get("synthetic"):
                n += 1
    return n


# ------------------------------------------------------------------
def run_scenario(
    label: str,
    base_events: list,
    specs: list[InjectionSpec],
    window_minutes: int,
    warmup: int,
    seed: int,
):
    print()
    print("=" * 110)
    print(f"SCENARIO: {label}")
    print("=" * 110)

    injector = Injector(window_minutes=window_minutes, warmup_windows=warmup, seed=seed)
    injected, records = injector.inject(base_events, specs)

    # Per-injection metrics
    print(f"{'type':28s} | {'win':>4s} | {'span':>5s} | "
          f"{'added':>6s} | {'removed':>8s} | {'vol_chg%':>9s} | "
          f"{'preserve':>8s} | {'mode':10s}")
    print("-" * 110)

    for r in records:
        added = r.n_events_injected
        removed = r.n_baseline_events_removed
        baseline_in_window = count_events_in_window(
            base_events, r.start_time, r.end_time, only_synthetic=False
        )
        final_in_window = count_events_in_window(
            injected, r.start_time, r.end_time, only_synthetic=None
        ) - count_events_in_window(
            base_events, r.start_time, r.end_time, only_synthetic=None
        )
        # volume_change = (final - baseline) / max(baseline, 1)
        base_cnt = count_events_in_window(
            base_events, r.start_time, r.end_time, only_synthetic=None
        )
        vol_chg_pct = 100.0 * (final_in_window) / max(base_cnt, 1)

        span = r.end_window - r.start_window + 1
        print(f"{r.anomaly_type:28s} | "
              f"{r.start_window:>4d} | "
              f"{span:>5d} | "
              f"{added:>6d} | "
              f"{removed:>8d} | "
              f"{vol_chg_pct:>8.1f}% | "
              f"{str(r.preserve_volume):>8s} | "
              f"{(r.mode or '-'):10s}")

    print("-" * 110)

    # Structural check via SNA on window graphs
    print()
    print("STRUCTURAL CHANGE CHECK (target window SNA vs window before)")
    print("-" * 110)

    cleaner = EventCleaner({"allow_self_loops": False, "deduplicate": True})
    normalizer = EventNormalizer({"lowercase_nodes": True, "strip_whitespace": True})
    replay = ReplayEngine({
        "window_minutes": window_minutes,
        "replay_speed": "fast",
        "start_time": None,
        "end_time": None,
        "max_windows": None,
    })
    builder = DynamicGraphBuilder({
        "directed": True, "weighted": True, "history_size": 24,
        "keep_cumulative_history": False, "track_interaction_types": True,
    })
    sna_engine = SNAEngine({
        "metrics": {
            "compute_path_length": False, "max_path_length_nodes": 500,
            "compute_betweenness": False, "betweenness_k": 50,
            "compute_closeness": False, "compute_pagerank": True,
        },
        "communities": {"algorithm": "louvain", "resolution": 1.0, "seed": 42},
    })

    cleaned = cleaner.clean(iter(injected))
    normalized = normalizer.normalize(cleaned)
    windows = replay.replay(normalized)

    sna_by_window = {}
    for snap in builder.build_from_windows(windows):
        sna_by_window[snap.window_id] = sna_engine.compute(snap)

    # For each injection, compare target window vs window-1
    print(f"{'type':28s} | {'win':>4s} | "
          f"{'Δdensity':>10s} | {'Δavg_deg':>10s} | "
          f"{'Δclust':>10s} | {'Δmodul':>10s} | {'Δcommunities':>14s}")
    print("-" * 110)
    for r in records:
        w = r.start_window
        if w not in sna_by_window or (w - 1) not in sna_by_window:
            print(f"{r.anomaly_type:28s} | {w:>4d} | (insufficient windows)")
            continue
        a = sna_by_window[w - 1]
        b = sna_by_window[w]
        dd = b.network.density - a.network.density
        da = b.network.avg_degree - a.network.avg_degree
        dc = b.network.avg_clustering - a.network.avg_clustering
        dm = b.communities.modularity - a.communities.modularity
        dcomm = b.communities.num_communities - a.communities.num_communities
        print(f"{r.anomaly_type:28s} | {w:>4d} | "
              f"{dd:>+10.6f} | {da:>+10.4f} | "
              f"{dc:>+10.4f} | {dm:>+10.4f} | {dcomm:>+14d}")
    print("-" * 110)


# ------------------------------------------------------------------
def main() -> int:
    base = load_yaml("app/config/settings.yaml")
    base["dataset"]["mode"] = "sample"
    base["dataset"]["sample"]["max_events"] = 5000

    adapter = get_adapter(base["dataset"]["adapter"], base["dataset"])
    adapter.load()
    base_events = list(adapter.iter_events())

    print("=" * 110)
    print("SEVERITY CALIBRATION VALIDATION")
    print("=" * 110)
    print(f"Dataset          : {base['dataset']['name']} (sample)")
    print(f"Base events      : {len(base_events)}")
    print(f"Window           : 15 min")
    print(f"Warm-up          : 22")
    print("=" * 110)

    # ---- SCENARIO A: volume-changing (all 6 at medium) ----
    specs_vol = [
        InjectionSpec(anomaly_type="NODE_ACTIVITY_BURST", target_window=30,
                      severity="medium", seed=101),
        InjectionSpec(anomaly_type="EDGE_BURST", target_window=40,
                      severity="medium", seed=201),
        InjectionSpec(anomaly_type="COORDINATED_GROUP", target_window=50,
                      severity="medium", seed=301),
        InjectionSpec(anomaly_type="COMMUNITY_PERTURBATION", target_window=60,
                      severity="medium", mode="densify", seed=401),
        InjectionSpec(anomaly_type="TEMPORAL_DRIFT", target_window=70,
                      severity="medium", seed=501),
        InjectionSpec(anomaly_type="NETWORK_STRUCTURAL_CHANGE", target_window=100,
                      severity="medium", mode="hub", seed=601),
    ]
    run_scenario("A — Volume-changing (all 6, medium)", base_events,
                 specs_vol, window_minutes=15, warmup=22, seed=42)

    # ---- SCENARIO B: volume-preserving (3 types) ----
    specs_vp = [
        InjectionSpec(anomaly_type="EDGE_BURST", target_window=40,
                      severity="medium", preserve_volume=True, seed=201),
        InjectionSpec(anomaly_type="COORDINATED_GROUP", target_window=50,
                      severity="medium", preserve_volume=True, seed=301),
        InjectionSpec(anomaly_type="COMMUNITY_PERTURBATION", target_window=60,
                      severity="medium", mode="densify", preserve_volume=True, seed=401),
    ]
    run_scenario("B — Volume-preserving (3 types, medium)", base_events,
                 specs_vp, window_minutes=15, warmup=22, seed=42)

    # ---- SCENARIO C: network structural change VP check ----
    specs_net_vp = [
        InjectionSpec(anomaly_type="NETWORK_STRUCTURAL_CHANGE", target_window=100,
                      severity="medium", mode="hub", preserve_volume=True, seed=601),
    ]
    run_scenario("C — Volume-preserving NETWORK_STRUCTURAL_CHANGE", base_events,
                 specs_net_vp, window_minutes=15, warmup=22, seed=42)

    print()
    print("=" * 110)
    print("✅ CALIBRATION VALIDATION COMPLETE")
    print("=" * 110)
    return 0


if __name__ == "__main__":
    sys.exit(main())

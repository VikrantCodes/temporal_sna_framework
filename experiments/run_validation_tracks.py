"""
Track Validation — 5K VC + 50K VP (Auto-Selected Dense Windows)
==============================================================
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime

import yaml

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine
from experiments.realistic_injector import RealisticTemporalInjector as Injector
from experiments.injector import InjectionSpec
from experiments.window_selector import select_dense_windows


logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("tracks")


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_events(base_cfg: dict, sample_events: int):
    cfg = dict(base_cfg)
    cfg["dataset"] = dict(base_cfg["dataset"])
    cfg["dataset"]["mode"] = "sample"
    cfg["dataset"]["sample"] = dict(base_cfg["dataset"].get("sample", {}))
    cfg["dataset"]["sample"]["max_events"] = sample_events

    adapter = get_adapter(cfg["dataset"]["adapter"], cfg["dataset"])
    adapter.load()
    return list(adapter.iter_events())


def build_sna_by_window(events, window_minutes: int):
    cleaner = EventCleaner({"allow_self_loops": False, "deduplicate": True})
    normalizer = EventNormalizer({"lowercase_nodes": True, "strip_whitespace": True})
    replay = ReplayEngine({
        "window_minutes": window_minutes,
        "replay_speed": "fast",
        "start_time": None, "end_time": None, "max_windows": None,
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
    cleaned = cleaner.clean(iter(events))
    normalized = normalizer.normalize(cleaned)
    windows = replay.replay(normalized)
    sna_by_window = {}
    for snap in builder.build_from_windows(windows):
        sna_by_window[snap.window_id] = sna_engine.compute(snap)
    return sna_by_window


def print_injection_table(label: str, records):
    print()
    print("-" * 140)
    print(f"{label}")
    print("-" * 140)
    print(f"{'type':28s} | {'win':>4s} | {'span':>4s} | "
          f"{'added':>6s} | {'removed':>7s} | "
          f"{'base':>5s} | {'final':>5s} | "
          f"{'net':>5s} | {'vol_chg':>10s} | {'VP_ok':>6s} | {'preserve_req':>12s}")
    print("-" * 140)
    for r in records:
        span = r.end_window - r.start_window + 1
        print(f"{r.anomaly_type:28s} | "
              f"{r.start_window:>4d} | "
              f"{span:>4d} | "
              f"{r.n_events_injected:>6d} | "
              f"{r.n_baseline_events_removed:>7d} | "
              f"{r.baseline_events_in_window:>5d} | "
              f"{r.final_events_in_window:>5d} | "
              f"{r.net_event_change:>+5d} | "
              f"{r.volume_change_ratio*100:>9.2f}% | "
              f"{str(r.volume_preservation_success):>6s} | "
              f"{str(r.preserve_volume):>12s}")
    print("-" * 140)


def print_structural_table(label: str, records, sna_by_window):
    print()
    print("-" * 130)
    print(f"STRUCTURAL CHECK — {label}")
    print("-" * 130)
    print(f"{'type':28s} | {'win':>4s} | "
          f"{'Δdens':>10s} | {'Δavg_deg':>10s} | "
          f"{'Δclust':>10s} | {'Δmodul':>10s} | {'Δcomm':>6s}")
    print("-" * 130)
    for r in records:
        w = r.start_window
        if w not in sna_by_window or (w - 1) not in sna_by_window:
            print(f"{r.anomaly_type:28s} | {w:>4d} | (insufficient)")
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
              f"{dc:>+10.4f} | {dm:>+10.4f} | {dcomm:>+6d}")
    print("-" * 130)


# ------------------------------------------------------------------
def main() -> int:
    base_cfg = load_yaml("app/config/settings.yaml")
    window_minutes = 15
    warmup = 22
    seed = 42

    # ============================================================
    # TRACK A — 5K VC (fixed windows, fast)
    # ============================================================
    print()
    print("=" * 140)
    print("TRACK A — 5000 events — Volume-Changing — 6 types (medium)")
    print("=" * 140)

    t0 = time.perf_counter()
    events_a = load_events(base_cfg, 5000)
    print(f"Loaded {len(events_a)} events in {time.perf_counter()-t0:.2f}s")

    specs_a = [
        InjectionSpec(anomaly_type="NODE_ACTIVITY_BURST", target_window=30, severity="medium", seed=101),
        InjectionSpec(anomaly_type="EDGE_BURST", target_window=40, severity="medium", seed=201),
        InjectionSpec(anomaly_type="COORDINATED_GROUP", target_window=50, severity="medium", seed=301),
        InjectionSpec(anomaly_type="COMMUNITY_PERTURBATION", target_window=60, severity="medium",
                      mode="densify", seed=401),
        InjectionSpec(anomaly_type="TEMPORAL_DRIFT", target_window=70, severity="medium", seed=501),
        InjectionSpec(anomaly_type="NETWORK_STRUCTURAL_CHANGE", target_window=100, severity="medium",
                      mode="hub", seed=601),
    ]
    injector_a = Injector(window_minutes=window_minutes, warmup_windows=warmup, seed=seed)
    injected_a, records_a = injector_a.inject(events_a, specs_a)
    print_injection_table("TRACK A — injection table", records_a)
    sna_a = build_sna_by_window(injected_a, window_minutes)
    print_structural_table("TRACK A", records_a, sna_a)
    runtime_a = time.perf_counter() - t0

    # ============================================================
    # TRACK B — 50K VP (auto-selected dense windows)
    # ============================================================
    print()
    print("=" * 140)
    print("TRACK B — 50000 events — Volume-Preserving — 4 types (medium)")
    print("=" * 140)

    t0 = time.perf_counter()
    events_b = load_events(base_cfg, 50000)
    print(f"Loaded {len(events_b)} events in {time.perf_counter()-t0:.2f}s")

    # Auto-select dense windows
    selected = select_dense_windows(
        events=events_b,
        window_minutes=window_minutes,
        warmup_windows=warmup,
        n_windows=4,
        min_baseline_events=200,
        min_spacing=5,
    )
    print(f"Auto-selected dense windows: {selected}")

    if len(selected) < 4:
        print(f"⚠️  Only {len(selected)} dense windows found. "
              f"Consider larger sample or lower min_baseline_events.")

    # Build specs using selected windows
    anomaly_types = [
        "EDGE_BURST",
        "COORDINATED_GROUP",
        "COMMUNITY_PERTURBATION",
        "NETWORK_STRUCTURAL_CHANGE",
    ]
    specs_b: list[InjectionSpec] = []
    for atype, w in zip(anomaly_types, selected):
        kwargs = dict(
            anomaly_type=atype,
            target_window=w,
            severity="medium",
            preserve_volume=True,
            seed=200 + hash(atype) % 1000,
        )
        if atype == "COMMUNITY_PERTURBATION":
            kwargs["mode"] = "densify"
        elif atype == "NETWORK_STRUCTURAL_CHANGE":
            kwargs["mode"] = "hub"
        specs_b.append(InjectionSpec(**kwargs))

    print(f"Track B target windows: {[s.target_window for s in specs_b]}")

    injector_b = Injector(window_minutes=window_minutes, warmup_windows=warmup,
                          seed=seed, volume_preservation_tolerance=0.05)
    injected_b, records_b = injector_b.inject(events_b, specs_b)
    print_injection_table("TRACK B — injection table (VP)", records_b)
    sna_b = build_sna_by_window(injected_b, window_minutes)
    print_structural_table("TRACK B", records_b, sna_b)
    runtime_b = time.perf_counter() - t0

    # ============================================================
    # SUMMARY
    # ============================================================
    print()
    print("=" * 140)
    print("SUMMARY")
    print("=" * 140)
    print(f"Track A (5K VC)  runtime : {runtime_a:.2f}s  ({len(records_a)} injections)")
    print(f"Track B (50K VP) runtime : {runtime_b:.2f}s ({len(records_b)} injections)")

    vp_pass = sum(1 for r in records_b if r.volume_preservation_success)
    print(f"Track B VP success       : {vp_pass}/{len(records_b)} within 5% tolerance")
    print()
    for r in records_b:
        status = "✅ VP" if r.volume_preservation_success else "❌ not VP"
        print(f"  {r.anomaly_type:28s} | "
              f"win={r.start_window:3d} | "
              f"base={r.baseline_events_in_window:4d} | "
              f"added={r.n_events_injected:4d} | "
              f"removed={r.n_baseline_events_removed:4d} | "
              f"vol_chg={r.volume_change_ratio*100:6.2f}% | {status}")
    print("=" * 140)
    return 0


if __name__ == "__main__":
    sys.exit(main())

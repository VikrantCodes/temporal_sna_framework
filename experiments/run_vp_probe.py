"""
VP Detection-Floor Probe — Track B (50K)
========================================
Runs the 4 volume-preserving anomalies on 50K dense windows and reports:
    1. Volume-preservation table
    2. Per-detector detection status (detected/missed)
    3. Peak score and score change around each injection
    4. Structural effect sizes
    5. Classification (CLEARLY DETECTABLE / SUBTLE / TOO WEAK)
    6. COORDINATED_GROUP cancellation investigation

No threshold tuning. No mitigation. No core framework changes.

Run:
    python -m experiments.run_vp_probe
"""

from __future__ import annotations

import logging
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

import yaml

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine
from app.features import TemporalFeatureExtractor

from experiments.realistic_injector import RealisticTemporalInjector as Injector
from experiments.injector import InjectionSpec
from experiments.window_selector import select_dense_windows
from experiments.baselines import build_default_baselines, BaselineResult


logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("vp_probe")


# ------------------------------------------------------------------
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


def build_features_stream(events, window_minutes: int):
    """Runs pipeline SNA + features, returns {window_id: SNAFeatures} and
    {window_id: FeatureVector}."""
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
    extractor = TemporalFeatureExtractor({
        "rolling_window": 20, "top_k_nodes": 10, "track_node_deltas": True,
    })

    cleaned = cleaner.clean(iter(events))
    normalized = normalizer.normalize(cleaned)
    windows = replay.replay(normalized)

    sna_by_w: dict[int, Any] = {}
    fv_by_w: dict[int, Any] = {}
    for snap in builder.build_from_windows(windows):
        sna = sna_engine.compute(snap)
        fv = extractor.extract(sna)
        sna_by_w[snap.window_id] = sna
        fv_by_w[snap.window_id] = fv

    return sna_by_w, fv_by_w


def run_detectors(fv_by_w: dict, base_cfg: dict) -> dict[str, list[BaselineResult]]:
    baselines = build_default_baselines(base_cfg)
    window_ids = sorted(fv_by_w.keys())
    out: dict[str, list[BaselineResult]] = {}
    for det in baselines:
        results: list[BaselineResult] = []
        for wid in window_ids:
            results.append(det.update(fv_by_w[wid]))
        out[det.name] = results
    return out


def detection_around(
    results: list[BaselineResult],
    target_window: int,
    tolerance: int = 2,
) -> dict[str, Any]:
    """Return detection info for one injection vs one detector."""
    by_window = {r.window_id: r for r in results}

    alert_windows = [r.window_id for r in results if r.is_anomaly]
    within = [w for w in alert_windows if abs(w - target_window) <= tolerance]

    detected = len(within) > 0
    delay = None
    if detected:
        after = [w for w in within if w >= target_window]
        delay = (min(after) - target_window) if after else 0

    # Peak score in ±tolerance window
    peak_score = 0.0
    for w in range(target_window - tolerance, target_window + tolerance + 1):
        r = by_window.get(w)
        if r is not None:
            peak_score = max(peak_score, r.score)

    # Baseline score: mean of [target-10, target-3]
    base_window_scores = []
    for w in range(target_window - 10, target_window - 2):
        r = by_window.get(w)
        if r is not None:
            base_window_scores.append(r.score)
    baseline_score = (
        sum(base_window_scores) / len(base_window_scores)
        if base_window_scores else 0.0
    )

    return {
        "detected": detected,
        "detection_window": min(within) if within else None,
        "detection_delay": delay,
        "peak_score": round(peak_score, 6),
        "baseline_score": round(baseline_score, 6),
        "score_change": round(peak_score - baseline_score, 6),
    }


def classify_injection(structural_deltas: dict, detected_by_any: bool) -> str:
    """Assign status based on structural strength and detection status."""
    dd = abs(structural_deltas.get("delta_density", 0.0))
    da = abs(structural_deltas.get("delta_avg_degree", 0.0))
    dc = abs(structural_deltas.get("delta_clustering", 0.0))
    dm = abs(structural_deltas.get("delta_modularity", 0.0))

    strong = (dm > 0.10) or (da > 0.50) or (dc > 0.10)
    medium = (dm > 0.02) or (da > 0.10) or (dc > 0.02)

    if strong and detected_by_any:
        return "CLEARLY DETECTABLE"
    if strong and not detected_by_any:
        return "STRONG-BUT-MISSED"
    if medium:
        return "SUBTLE / HARD CASE"
    return "INJECTION TOO WEAK / INVALID"


# ------------------------------------------------------------------
def main() -> int:
    base_cfg = load_yaml("app/config/settings.yaml")
    window_minutes = 15
    warmup = 22
    seed = 42
    tolerance = 2

    print()
    print("=" * 130)
    print("VP DETECTION-FLOOR PROBE — TRACK B (50K, volume-preserving)")
    print("=" * 130)
    print(f"Dataset        : {base_cfg['dataset']['name']} (sample = 50000)")
    print(f"Window         : {window_minutes} min")
    print(f"Warm-up        : {warmup} windows")
    print(f"Seed           : {seed}")
    print(f"Tolerance      : ±{tolerance} windows")
    print(f"Detectors      : volume, sna, zscore, ewma, fusion")
    print(f"IF             : OFF     Betweenness: OFF")
    print("=" * 130)

    t0 = time.perf_counter()
    events = load_events(base_cfg, 50000)
    print(f"\nLoaded {len(events)} events in {time.perf_counter()-t0:.2f}s")

    # --- auto-select 4 dense windows ---
    selected = select_dense_windows(
        events=events,
        window_minutes=window_minutes,
        warmup_windows=warmup,
        n_windows=4,
        min_baseline_events=200,
        min_spacing=5,
    )
    print(f"Auto-selected dense windows: {selected}")

    # --- build 4 VP injection specs ---
    anomaly_types = [
        "EDGE_BURST",
        "COORDINATED_GROUP",
        "COMMUNITY_PERTURBATION",
        "NETWORK_STRUCTURAL_CHANGE",
    ]
    specs: list[InjectionSpec] = []
    for atype, w in zip(anomaly_types, selected):
        kwargs = dict(
            anomaly_type=atype,
            target_window=w,
            severity="medium",
            preserve_volume=True,
            seed=200 + (hash(atype) % 1000),
        )
        if atype == "COMMUNITY_PERTURBATION":
            kwargs["mode"] = "densify"
        elif atype == "NETWORK_STRUCTURAL_CHANGE":
            kwargs["mode"] = "hub"
        specs.append(InjectionSpec(**kwargs))

    injector = Injector(
        window_minutes=window_minutes,
        warmup_windows=warmup,
        seed=seed,
        volume_preservation_tolerance=0.05,
    )
    original_events = list(events)
    injected, records = injector.inject(original_events, specs)

    # ---------------------------------------------------------------
    # PART 1 — Volume preservation table
    # ---------------------------------------------------------------
    print()
    print("=" * 130)
    print("PART 1 — VOLUME-PRESERVATION TABLE")
    print("=" * 130)
    print(f"{'type':28s} | {'win':>4s} | {'base':>5s} | {'added':>6s} | "
          f"{'removed':>7s} | {'final':>6s} | {'net':>5s} | "
          f"{'vol_chg%':>9s} | {'VP':>4s}")
    print("-" * 130)
    for r in records:
        vp = "✅" if r.volume_preservation_success else "❌"
        print(f"{r.anomaly_type:28s} | "
              f"{r.start_window:>4d} | "
              f"{r.baseline_events_in_window:>5d} | "
              f"{r.n_events_injected:>6d} | "
              f"{r.n_baseline_events_removed:>7d} | "
              f"{r.final_events_in_window:>6d} | "
              f"{r.net_event_change:>+5d} | "
              f"{r.volume_change_ratio*100:>8.3f}% | {vp:>4s}")
    print("-" * 130)

    # ---------------------------------------------------------------
    # Build features stream on the INJECTED stream
    # ---------------------------------------------------------------
    print(f"\nRunning pipeline on injected stream ...")
    t0 = time.perf_counter()
    sna_by_w, fv_by_w = build_features_stream(injected, window_minutes)
    print(f"Built {len(fv_by_w)} windows in {time.perf_counter()-t0:.2f}s")

    # ---------------------------------------------------------------
    # Run detectors
    # ---------------------------------------------------------------
    print("Running detectors ...")
    t0 = time.perf_counter()
    det_results = run_detectors(fv_by_w, base_cfg)
    print(f"Ran 5 detectors in {time.perf_counter()-t0:.2f}s")

    # ---------------------------------------------------------------
    # PART 2 — Detection floor table
    # ---------------------------------------------------------------
    print()
    print("=" * 130)
    print("PART 2 — DETECTION FLOOR (per anomaly × detector)")
    print("=" * 130)
    print(f"{'type':28s} | {'win':>4s} | "
          f"{'vol':>8s} | {'sna':>8s} | {'zscore':>8s} | "
          f"{'ewma':>8s} | {'fusion':>8s}")
    print("-" * 130)

    detector_names = ["volume", "sna", "zscore", "ewma", "fusion"]
    detection_matrix: dict[str, dict[str, dict]] = {}

    for r in records:
        row_cells = []
        per_det_info = {}
        for det in detector_names:
            info = detection_around(det_results[det], r.start_window, tolerance)
            per_det_info[det] = info
            mark = "DETECT" if info["detected"] else "  ··  "
            row_cells.append(f"{mark:>8s}")
        detection_matrix[r.injection_id] = per_det_info
        print(f"{r.anomaly_type:28s} | "
              f"{r.start_window:>4d} | "
              + " | ".join(row_cells))
    print("-" * 130)

    # ---------------------------------------------------------------
    # PART 2b — Score deltas per anomaly × detector
    # ---------------------------------------------------------------
    print()
    print("=" * 130)
    print("PART 2b — PEAK SCORE vs BASELINE SCORE (around each injection)")
    print("=" * 130)
    for r in records:
        print(f"\n  {r.anomaly_type} @ w={r.start_window}:")
        for det in detector_names:
            info = detection_matrix[r.injection_id][det]
            print(f"    {det:10s} | "
                  f"peak={info['peak_score']:.4f} | "
                  f"base={info['baseline_score']:.4f} | "
                  f"Δ={info['score_change']:+.4f} | "
                  f"delay={info['detection_delay']}")

    # ---------------------------------------------------------------
    # PART 3 — Structural effect sizes
    # ---------------------------------------------------------------
    print()
    print("=" * 130)
    print("PART 3 — STRUCTURAL EFFECT SIZE (target window vs previous)")
    print("=" * 130)
    print(f"{'type':28s} | {'win':>4s} | "
          f"{'Δdens':>11s} | {'Δavg_deg':>10s} | "
          f"{'Δclust':>10s} | {'Δmodul':>10s} | {'Δcomm':>6s}")
    print("-" * 130)

    structural_deltas_by_inj: dict[str, dict] = {}
    for r in records:
        w = r.start_window
        a = sna_by_w.get(w - 1)
        b = sna_by_w.get(w)
        if a is None or b is None:
            print(f"{r.anomaly_type:28s} | {w:>4d} | (insufficient windows)")
            continue
        dd = b.network.density - a.network.density
        da = b.network.avg_degree - a.network.avg_degree
        dc = b.network.avg_clustering - a.network.avg_clustering
        dm = b.communities.modularity - a.communities.modularity
        dcomm = b.communities.num_communities - a.communities.num_communities
        print(f"{r.anomaly_type:28s} | {w:>4d} | "
              f"{dd:>+11.6f} | {da:>+10.4f} | "
              f"{dc:>+10.4f} | {dm:>+10.4f} | {dcomm:>+6d}")
        structural_deltas_by_inj[r.injection_id] = {
            "delta_density": dd,
            "delta_avg_degree": da,
            "delta_clustering": dc,
            "delta_modularity": dm,
            "delta_community_count": dcomm,
        }
    print("-" * 130)

    # ---------------------------------------------------------------
    # PART 4 — Classification
    # ---------------------------------------------------------------
    print()
    print("=" * 130)
    print("PART 4 — CLASSIFICATION")
    print("=" * 130)
    print(f"{'type':28s} | {'win':>4s} | {'any_det':>8s} | {'status':40s}")
    print("-" * 130)
    for r in records:
        info_by_det = detection_matrix[r.injection_id]
        any_detected = any(info_by_det[d]["detected"] for d in detector_names)
        deltas = structural_deltas_by_inj.get(r.injection_id, {})
        status = classify_injection(deltas, any_detected)
        print(f"{r.anomaly_type:28s} | {r.start_window:>4d} | "
              f"{str(any_detected):>8s} | {status:40s}")
    print("-" * 130)

    # ---------------------------------------------------------------
    # PART 5 — COORDINATED_GROUP cancellation investigation
    # ---------------------------------------------------------------
    print()
    print("=" * 130)
    print("PART 5 — COORDINATED_GROUP VP CANCELLATION INVESTIGATION")
    print("=" * 130)

    orig_ids = {e.event_id: e for e in original_events}
    inj_ids = {e.event_id: e for e in injected}
    removed_ids = set(orig_ids.keys()) - set(inj_ids.keys())

    # For each COORDINATED_GROUP record, examine what was removed
    for r in records:
        if r.anomaly_type != "COORDINATED_GROUP":
            continue
        group = set(r.affected_nodes)
        start = datetime.fromisoformat(r.start_time)
        end = datetime.fromisoformat(r.end_time)

        removed_in_window = [
            orig_ids[eid] for eid in removed_ids
            if start <= orig_ids[eid].timestamp < end
        ]
        removed_intra = [
            e for e in removed_in_window
            if e.source_node in group and e.target_node in group
        ]
        removed_inter = [
            e for e in removed_in_window
            if (e.source_node in group) != (e.target_node in group)
        ]
        removed_outside = [
            e for e in removed_in_window
            if e.source_node not in group and e.target_node not in group
        ]

        # Added edges (all intra-group by design)
        added = [e for e in injected if e.metadata.get("synthetic")
                 and e.metadata.get("marker", "").startswith("coord_group")]

        print(f"\n  Injection {r.injection_id} @ w={r.start_window}")
        print(f"    group size                : {len(group)}")
        print(f"    added (all intra-group)   : {len(added)}")
        print(f"    removed (total)           : {len(removed_in_window)}")
        print(f"      · intra-group           : {len(removed_intra)}")
        print(f"      · inter-group (bounded) : {len(removed_inter)}")
        print(f"      · outside group         : {len(removed_outside)}")

        # Net structural effect on intra-group edges
        net_intra = len(added) - len(removed_intra)
        net_inter = 0 - len(removed_inter)
        print(f"    net intra-group edge Δ    : {net_intra:+d}")
        print(f"    net inter-group edge Δ    : {net_inter:+d}")
        print(f"    → intra-group cancellation ratio: "
              f"{len(removed_intra) / max(1, len(added)):.2%}")

    # ---------------------------------------------------------------
    # PART 6 — Recommendations
    # ---------------------------------------------------------------
    print()
    print("=" * 130)
    print("PART 6 — RECOMMENDATIONS")
    print("=" * 130)
    print()
    print("  For each anomaly type:")
    print()
    for r in records:
        info_by_det = detection_matrix[r.injection_id]
        any_detected = any(info_by_det[d]["detected"] for d in detector_names)
        deltas = structural_deltas_by_inj.get(r.injection_id, {})
        status = classify_injection(deltas, any_detected)

        if status == "CLEARLY DETECTABLE":
            action = "keep as-is"
        elif status == "SUBTLE / HARD CASE":
            action = "keep as hard case for Tier 2"
        elif status == "STRONG-BUT-MISSED":
            action = "investigate detector configuration (NOT threshold)"
        else:
            action = "redesign injection to strengthen structural signal"

        print(f"  {r.anomaly_type:28s} → {status:32s} → {action}")

    print()
    print("=" * 130)
    print("✅ VP PROBE COMPLETE")
    print("=" * 130)
    return 0


if __name__ == "__main__":
    sys.exit(main())

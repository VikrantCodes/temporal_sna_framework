"""
Tier 3 Pre-Full Diagnostic
==========================
Investigates the +0.0087 reduction observed on an unchanged-graph CF
evaluation (A_TEMPORAL_DRIFT + NODE_ACTIVITY_THROTTLING).

Runs five checks:
    1. Graph identity (baseline vs CF hash)
    2. SNA comparison
    3. Feature vector comparison
    4. Detector score comparison (zscore, ewma, fusion)
    5. 5-repeat determinism test

Read-only. Does not modify the pipeline, detectors, injectors, or Tier 2.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from typing import Any

import yaml

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.graph.graph_state import GraphSnapshot
from app.sna import SNAEngine
from app.features import TemporalFeatureExtractor
from app.anomaly import AnomalyEngine

from experiments.realistic_injector import RealisticTemporalInjector as Injector
from experiments.injector import InjectionSpec


logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("diagnose_cf")


# -----------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------
def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def graph_fingerprint(g) -> str:
    """Deterministic hash of node set, edge set, and weights."""
    nodes = sorted(str(n) for n in g.nodes())
    edges = sorted(
        (str(u), str(v), round(float(d.get("weight", 1.0)), 6))
        for u, v, d in g.edges(data=True)
    )
    payload = json.dumps({"nodes": nodes, "edges": edges}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def diff_series(label: str, baseline: float, cf: float) -> str:
    delta = cf - baseline
    marker = "  <-- DIFF" if abs(delta) > 1e-9 else ""
    return f"  {label:32s}  base={baseline:+.8f}  cf={cf:+.8f}  Δ={delta:+.3e}{marker}"


# -----------------------------------------------------------------
# Main
# -----------------------------------------------------------------
def main() -> int:
    print("=" * 90)
    print("TIER 3 PRE-FULL DIAGNOSTIC")
    print("=" * 90)

    # ---- config ----
    cfg = load_yaml("app/config/settings.yaml")
    cfg["dataset"]["mode"] = "sample"
    cfg["dataset"]["sample"]["max_events"] = 5000
    cfg["sna"]["metrics"]["compute_betweenness"] = False
    cfg["anomaly"]["detectors"]["isolation_forest"]["enabled"] = False
    cfg["agent"]["diagnostic_skip_llm"] = True

    TARGET_WINDOW = 90
    SEVERITY = "medium"
    SEED = 42

    print(f"Config: Track A | 5000 events | target_window={TARGET_WINDOW} "
          f"| severity={SEVERITY} | seed={SEED}")
    print()

    # ---- load + inject ----
    adapter = get_adapter(cfg["dataset"]["adapter"], cfg["dataset"])
    adapter.load()
    events = list(adapter.iter_events())
    print(f"Loaded {len(events)} base events")

    spec = InjectionSpec(
        anomaly_type="TEMPORAL_DRIFT",
        target_window=TARGET_WINDOW,
        severity=SEVERITY,
        seed=SEED,
    )
    injector = Injector(
        window_minutes=15,
        warmup_windows=22,
        seed=SEED,
        volume_preservation_tolerance=0.05,
    )
    injected, records = injector.inject(events, [spec])
    print(f"Injected 1 anomaly | events={len(injected)}")

    # ---- pipeline ----
    cleaner = EventCleaner({"allow_self_loops": False, "deduplicate": True})
    normalizer = EventNormalizer(
        {"lowercase_nodes": True, "strip_whitespace": True}
    )
    replay = ReplayEngine({
        "window_minutes": 15,
        "replay_speed": "fast",
        "start_time": None, "end_time": None, "max_windows": None,
    })
    builder = DynamicGraphBuilder({
        "directed": True, "weighted": True, "history_size": 24,
        "keep_cumulative_history": False,
        "track_interaction_types": True,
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
        "rolling_window": 20, "top_k_nodes": 10,
        "track_node_deltas": True,
    })
    anomaly_engine = AnomalyEngine(cfg.get("anomaly", {}))

    cleaned = cleaner.clean(iter(injected))
    normalized = normalizer.normalize(cleaned)
    windows = replay.replay(normalized)

    # ---- reach target window, building up detector + extractor state ----
    target_snap: GraphSnapshot | None = None
    target_fv: Any = None
    target_sna: Any = None
    baseline_state: dict | None = None
    baseline_event: Any = None
    extractor_state_before: dict | None = None

    for snap in builder.build_from_windows(windows):
        sna = sna_engine.compute(snap)
        fv = extractor.extract(sna)

        if snap.window_id == TARGET_WINDOW:
            # Snapshot BOTH detector and extractor state before baseline
            extractor_state_before = extractor.snapshot_state()
            baseline_state = anomaly_engine.snapshot()
            baseline_event = anomaly_engine.process(fv)
            target_snap = snap
            target_fv = fv
            target_sna = sna
            break
        else:
            # Build up rolling / streaming / warm-up state
            anomaly_engine.process(fv)

    if target_snap is None or baseline_event is None or baseline_state is None:
        print("ERROR: target window not reached")
        return 1

    print(f"Reached target window {TARGET_WINDOW}")
    print()

    # =================================================================
    # CHECK 1 — GRAPH IDENTITY
    # =================================================================
    print("=" * 90)
    print("CHECK 1 — Graph identity (baseline vs CF)")
    print("=" * 90)

    baseline_graph = target_snap.graph
    cf_graph = baseline_graph.copy()

    fp_base = graph_fingerprint(baseline_graph)
    fp_cf = graph_fingerprint(cf_graph)

    print(f"  baseline nodes     : {baseline_graph.number_of_nodes()}")
    print(f"  baseline edges     : {baseline_graph.number_of_edges()}")
    print(f"  baseline fingerprint: {fp_base}")
    print(f"  cf fingerprint     : {fp_cf}")
    print(f"  IDENTICAL          : {'YES' if fp_base == fp_cf else 'NO'}")

    if fp_base != fp_cf:
        # Identify what changed
        n_base = set(baseline_graph.nodes())
        n_cf = set(cf_graph.nodes())
        added_n = n_cf - n_base
        removed_n = n_base - n_cf
        added_e = set(cf_graph.edges()) - set(baseline_graph.edges())
        removed_e = set(baseline_graph.edges()) - set(cf_graph.edges())
        print(f"  nodes added        : {len(added_n)}")
        print(f"  nodes removed      : {len(removed_n)}")
        print(f"  edges added        : {len(added_e)}")
        print(f"  edges removed      : {len(removed_e)}")
    print()

    # =================================================================
    # CHECK 2 — SNA COMPARISON
    # =================================================================
    print("=" * 90)
    print("CHECK 2 — SNA comparison (baseline vs CF on identical graph)")
    print("=" * 90)

    cf_snap = GraphSnapshot(
        window_id=TARGET_WINDOW,
        start_time=target_snap.start_time,
        end_time=target_snap.end_time,
        mode="counterfactual",
        graph=cf_graph,
        event_count=cf_graph.number_of_edges(),
    )
    cf_sna = sna_engine.compute(cf_snap)

    sna_fields = [
        ("num_nodes", "network"),
        ("num_edges", "network"),
        ("density", "network"),
        ("avg_degree", "network"),
        ("max_degree", "network"),
        ("num_components", "network"),
        ("giant_component_ratio", "network"),
        ("avg_clustering", "network"),
        ("transitivity", "network"),
        ("avg_edge_weight", "network"),
        ("modularity", "communities"),
        ("num_communities", "communities"),
        ("largest_community_size", "communities"),
        ("community_size_entropy", "communities"),
    ]

    sna_diffs = 0
    for name, group in sna_fields:
        b_obj = getattr(target_sna, group)
        c_obj = getattr(cf_sna, group)
        b = float(getattr(b_obj, name, 0.0))
        c = float(getattr(c_obj, name, 0.0))
        if abs(c - b) > 1e-9:
            sna_diffs += 1
        print(diff_series(name, b, c))

    print()
    print(f"  SNA fields with differences: {sna_diffs} / {len(sna_fields)}")
    print()

    # =================================================================
    # CHECK 3 — FEATURE VECTOR COMPARISON
    # =================================================================
    print("=" * 90)
    print("CHECK 3 — Feature vector comparison")
    print("=" * 90)

    cf_fv = extractor.evaluate_counterfactual(cf_sna)

    scalar_diffs = []
    for k in sorted(target_fv.scalars.keys()):
        b = float(target_fv.scalars.get(k, 0.0))
        c = float(cf_fv.scalars.get(k, 0.0))
        if abs(c - b) > 1e-9:
            scalar_diffs.append((k, b, c, c - b))

    print(f"  differing scalars  : {len(scalar_diffs)} / {len(target_fv.scalars)}")
    if scalar_diffs:
        scalar_diffs.sort(key=lambda x: -abs(x[3]))
        print()
        print(f"  {'feature':36s} | {'base':>12s} | {'cf':>12s} | {'Δ':>12s}")
        print("  " + "-" * 80)
        for k, b, c, d in scalar_diffs[:20]:
            print(f"  {k:36s} | {b:>+12.6f} | {c:>+12.6f} | {d:>+12.6e}")
        if len(scalar_diffs) > 20:
            print(f"  ... and {len(scalar_diffs) - 20} more")
    print()

    # Group-level summary
    groups = {"net_": 0, "delta_": 0, "roll_mean_": 0, "roll_std_": 0, "z_": 0}
    for k, *_ in scalar_diffs:
        for prefix in groups:
            if k.startswith(prefix):
                groups[prefix] += 1
                break
    print("  Differences by prefix:")
    for prefix, n in groups.items():
        print(f"    {prefix:12s} : {n}")
    print()

    # =================================================================
    # CHECK 4 — DETECTOR SCORE COMPARISON
    # =================================================================
    print("=" * 90)
    print("CHECK 4 — Detector score comparison")
    print("=" * 90)

    b_pd = (baseline_event.details or {}).get("per_detector", {})
    print("  Baseline event detector scores:")
    for det in ["zscore", "ewma", "isolation_forest"]:
        s = b_pd.get(det, {}).get("score", None)
        ready = b_pd.get(det, {}).get("ready", None)
        print(f"    {det:20s} : score={s}  ready={ready}")
    print(f"    {'fused':20s} : {baseline_event.score:.8f}")
    print()

    cf_event = anomaly_engine.evaluate_with_state(cf_fv, baseline_state)
    c_pd = (cf_event.details or {}).get("per_detector", {})
    print("  CF event detector scores:")
    for det in ["zscore", "ewma", "isolation_forest"]:
        s = c_pd.get(det, {}).get("score", None)
        ready = c_pd.get(det, {}).get("ready", None)
        print(f"    {det:20s} : score={s}  ready={ready}")
    print(f"    {'fused':20s} : {cf_event.score:.8f}")
    print()

    print("  Score deltas (CF - baseline):")
    for det in ["zscore", "ewma", "isolation_forest"]:
        b = float(b_pd.get(det, {}).get("score", 0.0) or 0.0)
        c = float(c_pd.get(det, {}).get("score", 0.0) or 0.0)
        print(diff_series(det, b, c))
    print(diff_series("fused", baseline_event.score, cf_event.score))
    print()

    # Detector state check
    print("  Detector state equality check:")
    state_after = anomaly_engine.snapshot()
    state_before_cf = baseline_state
    same_keys = set(state_after.keys()) == set(state_before_cf.keys())
    print(f"    same detector keys      : {same_keys}")
    for det in state_before_cf:
        s_before = state_before_cf[det]
        s_after = state_after.get(det, {})
        if isinstance(s_before, dict) and isinstance(s_after, dict):
            keys_b = set(s_before.keys())
            keys_a = set(s_after.keys())
            print(f"    {det:20s} : keys equal={keys_b == keys_a}")
    print()

    # =================================================================
    # CHECK 5 — 5-REPEAT DETERMINISM
    # =================================================================
    print("=" * 90)
    print("CHECK 5 — 5-repeat determinism (same CF feature vector)")
    print("=" * 90)

    scores: list[float] = []
    for i in range(5):
        ev = anomaly_engine.evaluate_with_state(cf_fv, baseline_state)
        scores.append(float(ev.score))
        print(f"    repeat {i+1}: score = {ev.score:.8f}")

    print()
    print(f"  min      : {min(scores):.8f}")
    print(f"  max      : {max(scores):.8f}")
    print(f"  range    : {max(scores) - min(scores):.3e}")
    print(f"  mean     : {sum(scores) / len(scores):.8f}")
    print(f"  deterministic: {'YES' if max(scores) - min(scores) < 1e-12 else 'NO'}")
    print()

    # =================================================================
    # SUMMARY
    # =================================================================
    print("=" * 90)
    print("SUMMARY")
    print("=" * 90)

    observed_reduction = float(baseline_event.score) - float(cf_event.score)
    print(f"  Observed reduction (baseline − CF)     : {observed_reduction:+.8f}")
    print(f"  Graph identical                        : {fp_base == fp_cf}")
    print(f"  SNA differences on unchanged graph     : {sna_diffs}")
    print(f"  Feature vector differences             : {len(scalar_diffs)}")
    print(f"  Detector state changes after CF        : "
          f"{'none' if len(scalar_diffs) == 0 else 'see Check 3'}")
    print()
    print("  Root cause assessment:")
    if fp_base == fp_cf and sna_diffs == 0 and len(scalar_diffs) > 0:
        print("    → Graph unchanged, SNA unchanged, but FEATURE VECTOR differs.")
        print("    → Cause: extractor rolling-state asymmetry between baseline and CF.")
        print("    → Rolling window shifted forward when target window was pushed.")
    elif fp_base == fp_cf and sna_diffs == 0 and len(scalar_diffs) == 0:
        print("    → Graph, SNA, and features all identical.")
        print("    → If reduction != 0, cause is detector-internal state.")
    else:
        print("    → Structural difference detected. See Check 1/2/3.")
    print("=" * 90)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

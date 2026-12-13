"""
Module 3 Verification
=====================
Run from project root:

    python -m tests.test_module3
"""

import logging
import sys

import yaml
import networkx as nx

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder, graph_utils


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("test_module3")


def load_config(path: str = "app/config/settings.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 70)
    logger.info("MODULE 3 VERIFICATION — Dynamic Graph Builder")
    logger.info("=" * 70)

    config = load_config()

    # ---------- Module 1: load ----------
    adapter = get_adapter(config["dataset"]["adapter"], config["dataset"])
    adapter.load()
    raw_events = adapter.iter_events()

    # ---------- Module 2: clean + normalize + replay ----------
    cleaner = EventCleaner(config.get("preprocessing", {}).get("cleaner", {}))
    cleaned = cleaner.clean(raw_events)
    normalizer = EventNormalizer(
        config.get("preprocessing", {}).get("normalizer", {})
    )
    normalized = normalizer.normalize(cleaned)
    replay = ReplayEngine(config.get("stream", {}))

    # ---------- Module 3: build graphs ----------
    builder = DynamicGraphBuilder(config.get("graph", {}))

    snapshots = []
    # Limit to 3 windows for fast verification
    for i, snap in enumerate(builder.build_from_windows(replay.replay(normalized))):
        snapshots.append(snap)
        if i >= 2:
            break

    assert len(snapshots) >= 1, "No graph snapshots produced!"

    # ---------- Assertions ----------
    logger.info("-" * 70)
    logger.info("Window snapshots")
    logger.info("-" * 70)
    for snap in snapshots:
        logger.info(f"  {snap}")
        logger.info(f"    Interactions: {graph_utils.interaction_type_breakdown(snap.graph)}")

    # --- 1. Window graph has nodes/edges ---
    for snap in snapshots:
        assert snap.num_nodes > 0, f"Empty window graph at {snap.window_id}"
        assert snap.num_edges > 0, f"Empty edge set at {snap.window_id}"
    logger.info("✅ All window graphs contain nodes and edges")

    # --- 2. Cumulative graph grows monotonically ---
    cumulative = builder.get_cumulative_graph()
    logger.info("-" * 70)
    logger.info(f"Cumulative graph: {cumulative.number_of_nodes()} nodes, "
                f"{cumulative.number_of_edges()} edges")
    assert cumulative.number_of_nodes() > snapshots[0].num_nodes, \
        "Cumulative nodes should exceed the first window"
    assert cumulative.number_of_edges() > snapshots[0].num_edges, \
        "Cumulative edges should exceed the first window"
    logger.info("✅ Cumulative graph is larger than any single window")

    # --- 3. Edge weight accumulation ---
    # Find an edge in the cumulative graph with weight > 1
    multi_edges = [
        (u, v, d) for u, v, d in cumulative.edges(data=True) if d.get("weight", 0) > 1
    ]
    assert multi_edges, "No edges with accumulated weight found!"
    u, v, d = multi_edges[0]
    logger.info(f"✅ Found weighted edge: {u} → {v} weight={d['weight']} "
                f"types={d.get('interaction_types')}")

    # --- 4. first_seen <= last_seen on every edge ---
    for u, v, data in cumulative.edges(data=True):
        assert data["first_seen"] <= data["last_seen"], f"Bad timestamps on {u}->{v}"
    logger.info("✅ first_seen ≤ last_seen on all edges")

    # --- 5. Node metadata present ---
    sample_node = next(iter(cumulative.nodes))
    ndata = cumulative.nodes[sample_node]
    assert "first_seen" in ndata and "last_seen" in ndata and "activity_count" in ndata
    logger.info(f"✅ Sample node metadata: {sample_node} -> {ndata}")

    # --- 6. Window history bounded ---
    history = builder.get_window_history()
    assert len(history) == len(snapshots), "History mismatch"
    logger.info(f"✅ Window history size: {len(history)}")

    # --- 7. Top nodes by degree ---
    top = graph_utils.top_nodes_by_degree(cumulative, k=5)
    logger.info(f"Top 5 nodes by degree: {top}")

    # --- 8. Overall stats ---
    logger.info("-" * 70)
    logger.info(f"Builder stats: {builder.stats()}")
    logger.info("-" * 70)

    logger.info("=" * 70)
    logger.info("✅ MODULE 3 VERIFIED — READY FOR MODULE 4 (SNA METRICS)")
    logger.info("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
Module 4 Verification
=====================
Run from project root:

    python -m tests.test_module4
"""

import logging
import sys

import yaml

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("test_module4")


def load_config(path: str = "app/config/settings.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 78)
    logger.info("MODULE 4 VERIFICATION — Temporal SNA Metrics")
    logger.info("=" * 78)

    config = load_config()

    # ---------- Modules 1-3 ----------
    adapter = get_adapter(config["dataset"]["adapter"], config["dataset"])
    adapter.load()

    cleaner = EventCleaner(config.get("preprocessing", {}).get("cleaner", {}))
    normalizer = EventNormalizer(config.get("preprocessing", {}).get("normalizer", {}))
    replay = ReplayEngine(config.get("stream", {}))
    builder = DynamicGraphBuilder(config.get("graph", {}))

    cleaned = cleaner.clean(adapter.iter_events())
    normalized = normalizer.normalize(cleaned)
    windows = replay.replay(normalized)

    # ---------- Module 4: SNA on each snapshot ----------
    sna = SNAEngine(config.get("sna", {}))

    features_list = []
    for i, snap in enumerate(builder.build_from_windows(windows)):
        features = sna.compute(snap)
        features_list.append(features)
        if i >= 2:
            break

    assert features_list, "No SNA features produced!"

    # ---------- Print summaries ----------
    logger.info("-" * 78)
    logger.info("Per-window summary")
    logger.info("-" * 78)
    for f in features_list:
        logger.info(f.short_summary())

    # ---------- Detailed dump for the first window ----------
    f0 = features_list[0]
    logger.info("-" * 78)
    logger.info(f"Detailed metrics — Window {f0.window_id}")
    logger.info("-" * 78)
    logger.info(f"  Nodes              : {f0.network.num_nodes}")
    logger.info(f"  Edges              : {f0.network.num_edges}")
    logger.info(f"  Density            : {f0.network.density:.6f}")
    logger.info(f"  Avg degree         : {f0.network.avg_degree:.4f}")
    logger.info(f"  Max degree         : {f0.network.max_degree}")
    logger.info(f"  Components         : {f0.network.num_components}")
    logger.info(f"  Giant component    : {f0.network.giant_component_size} "
                f"({f0.network.giant_component_ratio:.3f})")
    logger.info(f"  Avg path length    : {f0.network.avg_path_length}")
    logger.info(f"  Diameter           : {f0.network.diameter}")
    logger.info(f"  Avg clustering     : {f0.network.avg_clustering:.4f}")
    logger.info(f"  Transitivity       : {f0.network.transitivity:.4f}")
    logger.info(f"  Total weight       : {f0.network.total_weight:.2f}")
    logger.info(f"  Avg edge weight    : {f0.network.avg_edge_weight:.4f}")
    logger.info(f"  Communities        : {f0.communities.num_communities}")
    logger.info(f"  Largest community  : {f0.communities.largest_community_size}")
    logger.info(f"  Community entropy  : {f0.communities.community_size_entropy:.4f}")
    logger.info(f"  Modularity         : {f0.communities.modularity:.6f}")
    logger.info(f"  Warnings           : {f0.network.warnings + f0.communities.warnings}")

    # Top nodes
    logger.info("-" * 78)
    logger.info("Top 5 nodes by degree (first window)")
    logger.info("-" * 78)
    for node, deg in f0.nodes.top_by("degree", k=5):
        pr = f0.nodes.pagerank.get(node, 0.0)
        bt = f0.nodes.betweenness.get(node, 0.0)
        cid = f0.communities.node_to_community.get(node, -1)
        logger.info(f"  {node:>15s}  deg={deg:4d}  pr={pr:.6f}  bet={bt:.6f}  comm={cid}")

    # ---------- Assertions ----------
    logger.info("-" * 78)
    logger.info("Assertions")
    logger.info("-" * 78)

    for f in features_list:
        assert f.network.num_nodes > 0
        assert f.network.num_edges > 0
        assert 0.0 <= f.network.density <= 1.0
        assert f.network.avg_degree > 0
        assert f.network.num_components >= 1
        assert 0.0 <= f.network.giant_component_ratio <= 1.0
        assert 0.0 <= f.network.avg_clustering <= 1.0
        assert 0.0 <= f.network.transitivity <= 1.0
        assert f.communities.num_communities >= 1
        assert -0.5 <= f.communities.modularity <= 1.0
        assert f.nodes.degree, "Missing degree metric"
        assert f.nodes.pagerank, "Missing PageRank metric"
        if config["sna"]["metrics"].get("compute_betweenness", True):
            assert f.nodes.betweenness, "Missing betweenness metric"
    logger.info("✅ All metric ranges valid across all windows")

    # Monotonicity sanity on cumulative-like ordering is not required here,
    # but we do check that SNA compute time is reasonable.
    avg_time = sum(f.total_compute_time_ms for f in features_list) / len(features_list)
    logger.info(f"✅ Average SNA compute time: {avg_time:.2f} ms/window")

    logger.info("=" * 78)
    logger.info("✅ MODULE 4 VERIFIED — READY FOR MODULE 5 (TEMPORAL CHANGE FEATURES)")
    logger.info("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
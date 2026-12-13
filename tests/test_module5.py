"""
Module 5 Verification
=====================
Run from project root:

    python -m tests.test_module5
"""

import logging
import math
import sys

import numpy as np
import yaml

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine
from app.features import TemporalFeatureExtractor, FeatureStore


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("test_module5")


def load_config(path: str = "app/config/settings.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 78)
    logger.info("MODULE 5 VERIFICATION — Temporal Change Features")
    logger.info("=" * 78)

    config = load_config()

    # ---------- Modules 1-3 ----------
    adapter = get_adapter(config["dataset"]["adapter"], config["dataset"])
    adapter.load()

    cleaner = EventCleaner(config.get("preprocessing", {}).get("cleaner", {}))
    normalizer = EventNormalizer(config.get("preprocessing", {}).get("normalizer", {}))
    replay = ReplayEngine(config.get("stream", {}))
    builder = DynamicGraphBuilder(config.get("graph", {}))

    # ---------- Module 4: SNA ----------
    sna_engine = SNAEngine(config.get("sna", {}))

    # ---------- Module 5: features ----------
    extractor = TemporalFeatureExtractor(config.get("features", {}))
    store = FeatureStore(maxlen=500)

    cleaned = cleaner.clean(adapter.iter_events())
    normalized = normalizer.normalize(cleaned)
    windows = replay.replay(normalized)

    # Let's process up to 8 windows to exercise rolling & deltas
    MAX_WINDOWS = 8
    sna_stream = (
        sna_engine.compute(snap)
        for i, snap in enumerate(builder.build_from_windows(windows))
        if i < MAX_WINDOWS
    )

    feature_vectors = []
    for fv in extractor.run(sna_stream):
        store.append(fv)
        feature_vectors.append(fv)

    assert feature_vectors, "No feature vectors produced!"

    # ---------- Report ----------
    logger.info("-" * 78)
    logger.info("Feature vectors per window")
    logger.info("-" * 78)
    for fv in feature_vectors:
        logger.info(
            f"  window={fv.window_id:02d}  scalars={len(fv.scalars):3d}  "
            f"top_k_sets={list(fv.node_deltas.keys()) if fv.node_deltas else []}"
        )

    # ---------- Assertions ----------
    logger.info("-" * 78)
    logger.info("Assertions")
    logger.info("-" * 78)

    # 1. Every vector has base features
    sample = feature_vectors[0].scalars
    for key in ("net_density", "net_avg_degree", "net_modularity",
                "delta_density", "roll_mean_density", "z_density"):
        assert key in sample, f"missing key '{key}' in first feature vector"
    logger.info("✅ All expected base/delta/rolling/z keys are present")

    # 2. First window: all deltas are 0
    fv0 = feature_vectors[0]
    zero_deltas = [k for k, v in fv0.scalars.items()
                   if k.startswith("delta_") and v != 0.0]
    assert not zero_deltas, f"first window has non-zero deltas: {zero_deltas}"
    logger.info("✅ First window has zero deltas (no previous window)")

    # 3. Rolling stats after 2+ windows -> z-score non-zero for at least one metric
    if len(feature_vectors) >= 3:
        z_nonzero = any(
            abs(fv.scalars.get("z_density", 0.0)) > 0.0
            for fv in feature_vectors[2:]
        )
        assert z_nonzero, "No non-zero z-score after 3+ windows"
        logger.info("✅ Z-scores populate after enough windows")

    # 4. No NaN/inf anywhere
    bad = []
    for fv in feature_vectors:
        for k, v in fv.scalars.items():
            if math.isnan(v) or math.isinf(v):
                bad.append((fv.window_id, k, v))
    assert not bad, f"NaN/inf found: {bad[:5]}"
    logger.info("✅ No NaN or inf values in any feature")

    # 5. Node deltas present from second window onwards
    if len(feature_vectors) >= 2:
        keys = set(feature_vectors[1].node_deltas.keys())
        assert {"top_degree_increase", "top_pagerank_increase",
                "top_betweenness_increase"}.issubset(keys), \
            f"missing node-delta keys: {keys}"
        assert len(feature_vectors[1].node_deltas["top_degree_increase"]) > 0
        logger.info("✅ Node delta top-K sets populated from window 2")

    # 6. FeatureStore matrix
    matrix, names = store.to_matrix()
    assert matrix.shape[0] == len(feature_vectors)
    assert matrix.shape[1] == len(names)
    assert matrix.shape[1] > 0
    logger.info(f"✅ FeatureStore matrix: shape={matrix.shape}, "
                f"features={len(names)}")

    # 7. Prefix-filtered matrix
    subset_matrix, subset_names = store.to_matrix_for(["delta_", "z_"])
    assert subset_matrix.shape[1] == len(subset_names) > 0
    logger.info(f"✅ Subset matrix (delta_*/z_*): "
                f"shape={subset_matrix.shape}")

    # 8. Summary
    logger.info("-" * 78)
    logger.info(f"FeatureStore summary: {store.summary()}")
    logger.info("-" * 78)

    logger.info("=" * 78)
    logger.info("✅ MODULE 5 VERIFIED — READY FOR MODULE 6 (ANOMALY DETECTION)")
    logger.info("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
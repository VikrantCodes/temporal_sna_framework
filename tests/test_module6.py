"""
Module 6 Verification
=====================
Run from project root:

    python -m tests.test_module6
"""

import logging
import sys

import yaml

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine
from app.features import TemporalFeatureExtractor, FeatureStore
from app.anomaly import AnomalyEngine


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("test_module6")


def load_config(path: str = "app/config/settings.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 78)
    logger.info("MODULE 6 VERIFICATION — Anomaly Detection")
    logger.info("=" * 78)

    config = load_config()

    # ---------- Modules 1-5 ----------
    adapter = get_adapter(config["dataset"]["adapter"], config["dataset"])
    adapter.load()

    cleaner = EventCleaner(config.get("preprocessing", {}).get("cleaner", {}))
    normalizer = EventNormalizer(config.get("preprocessing", {}).get("normalizer", {}))
    replay = ReplayEngine(config.get("stream", {}))
    builder = DynamicGraphBuilder(config.get("graph", {}))

    sna_engine = SNAEngine(config.get("sna", {}))
    extractor = TemporalFeatureExtractor(config.get("features", {}))
    store = FeatureStore(maxlen=1000)

    cleaned = cleaner.clean(adapter.iter_events())
    normalized = normalizer.normalize(cleaned)
    windows = replay.replay(normalized)

    # ---------- Limit for fast test ----------
    MAX_WINDOWS = 25
    sna_stream = (
        sna_engine.compute(snap)
        for i, snap in enumerate(builder.build_from_windows(windows))
        if i < MAX_WINDOWS
    )
    fv_stream = extractor.run(sna_stream)

    # ---------- Module 6: Anomaly ----------
    engine = AnomalyEngine(config.get("anomaly", {}))

    events = []
    for fv in fv_stream:
        store.append(fv)
        events.append(engine.process(fv))

    assert events, "No anomaly events produced!"

    # ---------- Report ----------
    logger.info("-" * 78)
    logger.info("Per-window anomaly events")
    logger.info("-" * 78)
    for e in events:
        logger.info(
            f"  w={e.window_id:02d}  score={e.score:.4f}  "
            f"risk={e.risk:8s}  sources={e.sources}"
        )

    # ---------- Assertions ----------
    logger.info("-" * 78)
    logger.info("Assertions")
    logger.info("-" * 78)

    # 1. Event structure valid
    for e in events:
        assert 0.0 <= e.score <= 1.0, f"score out of range: {e.score}"
        assert e.risk in {"low", "medium", "high", "critical"}
        assert e.level in {"node", "edge", "community", "network",
                           "contextual", "mixed"}
        assert isinstance(e.anomaly_id, str) and len(e.anomaly_id) > 0
    logger.info("✅ All AnomalyEvent objects structurally valid")

    # 2. Warmup behaviour: isolation forest not ready for first ~8 windows
    early_ready = [
        e for e in events[:3]
        if e.details["per_detector"].get("isolation_forest", {}).get("ready")
    ]
    assert not early_ready, "Isolation Forest should NOT be ready during warmup"
    logger.info("✅ Isolation Forest warms up as expected")

    # 3. Ready afterwards
    late_ready = [
        e for e in events[10:]
        if e.details["per_detector"].get("isolation_forest", {}).get("ready")
    ]
    assert late_ready, "Isolation Forest should be ready after warmup"
    logger.info("✅ Isolation Forest becomes ready after warmup")

    # 4. Fusion weights respected: combined score is bounded
    for e in events:
        assert 0.0 <= e.details["weighted_score"] <= 1.0
    logger.info("✅ Weighted score in [0, 1] for all windows")

    # 5. At least one detector contributed
    for e in events[1:]:
        assert e.sources, f"window {e.window_id} has no contributing detectors"
    logger.info("✅ Every post-warmup window has ≥ 1 contributing detector")

    # 6. Summary
    logger.info("-" * 78)
    logger.info(f"Engine summary: {engine.summary()}")
    logger.info("-" * 78)

    logger.info("=" * 78)
    logger.info("✅ MODULE 6 VERIFIED — READY FOR MODULE 7 (RISK + AI AGENT)")
    logger.info("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
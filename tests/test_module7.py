"""
Module 7 Verification
=====================
Run from project root:

    python -m tests.test_module7

The test works whether or not LM Studio is running:
    - If LM Studio is available, source='lm_studio'
    - Otherwise, source='fallback'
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
from app.risk import RiskAssessor
from app.agent import MonitoringAgent, VALID_ACTION_TYPES


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("test_module7")


def load_config(path: str = "app/config/settings.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 78)
    logger.info("MODULE 7 VERIFICATION — Risk Assessment + AI Monitoring Agent")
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

    # Limit windows for a fast test
    MAX_WINDOWS = 15
    sna_stream = (
        sna_engine.compute(snap)
        for i, snap in enumerate(builder.build_from_windows(windows))
        if i < MAX_WINDOWS
    )
    fv_stream = extractor.run(sna_stream)

    # ---------- Module 6 ----------
    anomaly_engine = AnomalyEngine(config.get("anomaly", {}))

    # ---------- Module 7 ----------
    risk_assessor = RiskAssessor(config.get("risk", {}))
    agent = MonitoringAgent(config.get("agent", {}))

    logger.info(f"Agent LLM health: {agent.stats()['llm_health']}")

    results: list[dict] = []
    for fv in fv_stream:
        store.append(fv)
        event = anomaly_engine.process(fv)
        risk = risk_assessor.assess(event)
        decision = agent.decide(event, risk, fv.node_deltas)
        results.append({"fv": fv, "event": event, "risk": risk, "decision": decision})

    assert results, "No results produced!"

    # ---------- Report ----------
    logger.info("-" * 78)
    logger.info("Per-window risk + action")
    logger.info("-" * 78)
    for r in results:
        e, rk, d = r["event"], r["risk"], r["decision"]
        logger.info(
            f"  w={e.window_id:02d}  score={e.score:.3f}  "
            f"risk={rk.risk_level:8s} ({rk.risk_score:.2f})  "
            f"action={d.action:32s}  src={d.source:8s}  conf={d.confidence:.2f}"
        )

    # ---------- Assertions ----------
    logger.info("-" * 78)
    logger.info("Assertions")
    logger.info("-" * 78)

    # 1. Risk level is valid
    for r in results:
        assert r["risk"].risk_level in {"low", "medium", "high", "critical"}
        assert 0.0 <= r["risk"].risk_score <= 1.0
    logger.info("✅ All risk assessments structurally valid")

    # 2. Action is from the allowed catalog
    for r in results:
        assert r["decision"].action in VALID_ACTION_TYPES, (
            f"invalid action: {r['decision'].action}"
        )
    logger.info("✅ Every action comes from the allowed catalog")

    # 3. Confidence in [0, 1]
    for r in results:
        assert 0.0 <= r["decision"].confidence <= 1.0
    logger.info("✅ All confidences are within [0, 1]")

    # 4. Fallback works if LLM is unavailable
    if not agent.stats()["llm_health"]["available"]:
        assert all(r["decision"].source == "fallback" for r in results), \
            "LLM not available but some decisions were not fallback"
        logger.info("✅ Fallback policy handles all decisions (LLM offline)")
    else:
        logger.info("✅ LLM reachable; mixed sources expected")

    # 5. NO_ACTION is used on low-risk windows
    low_risk_decisions = [
        r["decision"].action for r in results if r["risk"].risk_level == "low"
    ]
    if low_risk_decisions:
        assert all(a == "NO_ACTION" for a in low_risk_decisions), \
            "Low risk windows should map to NO_ACTION in fallback"
        logger.info("✅ Low-risk windows map to NO_ACTION")

    # 6. Agent stats
    logger.info("-" * 78)
    logger.info(f"Agent stats: {agent.stats()}")
    logger.info("-" * 78)

    logger.info("=" * 78)
    logger.info("✅ MODULE 7 VERIFIED — READY FOR MODULE 8 (MITIGATION + VERIFICATION)")
    logger.info("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
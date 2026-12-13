"""
Module 1 Verification Test
==========================
Run this before moving to Module 2.

    python -m tests.test_module1
"""

import logging
import sys
from pathlib import Path

import yaml

from app.ingestion import get_adapter
from app.core.schema import CanonicalEvent
from app.ingestion.validators import validate_event


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("test_module1")


def load_config(path: str = "app/config/settings.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 70)
    logger.info("MODULE 1 VERIFICATION")
    logger.info("=" * 70)

    # --- 1. Load config ---
    config = load_config()
    logger.info(f"Dataset: {config['dataset']['name']}")
    logger.info(f"Adapter: {config['dataset']['adapter']}")

    # --- 2. Get adapter ---
    adapter = get_adapter(
        config["dataset"]["adapter"],
        config["dataset"],
    )
    logger.info(f"Adapter instantiated: {type(adapter).__name__}")

    # --- 3. Load ---
    adapter.load()
    stats = adapter.stats()
    logger.info(f"Stats: {stats}")

    # --- 4. Verify chronological order ---
    events = list(adapter.iter_events())
    assert len(events) > 0, "No events loaded!"

    timestamps = [e.timestamp for e in events]
    assert timestamps == sorted(timestamps), "Events NOT sorted!"
    logger.info("✅ Events are chronologically sorted")

    # --- 5. Verify schema ---
    first = events[0]
    assert isinstance(first, CanonicalEvent)
    assert first.event_id
    assert first.source_node
    assert first.target_node
    assert first.interaction_type in {"mention", "reply", "retweet", "unknown"}
    logger.info(f"✅ First event: {first.source_node} → {first.target_node} "
                f"({first.interaction_type}) @ {first.timestamp}")

    last = events[-1]
    logger.info(f"✅ Last event:  {last.source_node} → {last.target_node} "
                f"({last.interaction_type}) @ {last.timestamp}")

    # --- 6. Verify all events pass validation ---
    bad = 0
    for e in events:
        ok, reason = validate_event(e)
        if not ok:
            bad += 1
            if bad <= 5:
                logger.warning(f"Invalid event: {reason}")
    assert bad == 0, f"{bad} invalid events found!"
    logger.info(f"✅ All {len(events)} events pass validation")

    # --- 7. Interaction type distribution ---
    logger.info("Interaction types:")
    for k, v in stats["interaction_types"].items():
        logger.info(f"   {k:10s}: {v}")

    logger.info("=" * 70)
    logger.info("✅ MODULE 1 VERIFIED — READY FOR MODULE 2")
    logger.info("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
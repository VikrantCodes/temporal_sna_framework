"""
Module 2 Verification
=====================
Run from project root:

    python -m tests.test_module2
"""

import logging
import sys

import yaml

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine, ReplayMode


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("test_module2")


def load_config(path: str = "app/config/settings.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 70)
    logger.info("MODULE 2 VERIFICATION — Preprocessing + Replay Engine")
    logger.info("=" * 70)

    config = load_config()

    # ----------------------------------------------------------------
    # 1. Load raw events via adapter
    # ----------------------------------------------------------------
    adapter = get_adapter(
        config["dataset"]["adapter"],
        config["dataset"],
    )
    adapter.load()
    raw_events = adapter.iter_events()

    # ----------------------------------------------------------------
    # 2. Clean
    # ----------------------------------------------------------------
    cleaner = EventCleaner(config.get("preprocessing", {}).get("cleaner", {}))
    cleaned = cleaner.clean(raw_events)

    # ----------------------------------------------------------------
    # 3. Normalize
    # ----------------------------------------------------------------
    normalizer = EventNormalizer(
        config.get("preprocessing", {}).get("normalizer", {})
    )
    normalized = normalizer.normalize(cleaned)

    # ----------------------------------------------------------------
    # 4. Replay (materialize for verification)
    # ----------------------------------------------------------------
    replay = ReplayEngine(config.get("stream", {}))
    windows = list(replay.replay(normalized))

    # ----------------------------------------------------------------
    # 5. Assertions
    # ----------------------------------------------------------------
    assert len(windows) > 0, "No windows emitted!"

    # --- Window integrity ---
    total_events = sum(w.event_count for w in windows)
    logger.info(f"Windows emitted : {len(windows)}")
    logger.info(f"Total events    : {total_events}")

    # --- Chronology check ---
    for i in range(1, len(windows)):
        prev = windows[i - 1]
        curr = windows[i]
        assert prev.end_time <= curr.start_time, (
            f"Window overlap: {prev.end_time} > {curr.start_time}"
        )
    logger.info("✅ Windows are strictly chronological, no overlap")

    # --- Duration check ---
    expected_dur = replay.window_seconds
    for w in windows[:-1]:
        actual = int(w.duration_seconds)
        assert actual == expected_dur, f"Window {w.window_id} has wrong duration: {actual}"
    logger.info(f"✅ All full windows are {replay.window_minutes} minutes")

    # --- Cleaning stats ---
    cs = cleaner.stats.summary()
    logger.info(f"Cleaning stats: {cs}")

    # --- Interaction types in first window ---
    w0 = windows[0]
    logger.info(f"First window: {w0}")
    logger.info(f"  Interaction breakdown: {w0.interaction_breakdown()}")
    logger.info(f"  Unique nodes: {len(w0.unique_nodes())}")

    # --- Last window ---
    logger.info(f"Last window : {windows[-1]}")

    # --- Replay stats ---
    logger.info(f"Replay stats: {replay.stats()}")

    logger.info("=" * 70)
    logger.info("✅ MODULE 2 VERIFIED — READY FOR MODULE 3 (GRAPH BUILDER)")
    logger.info("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""Opt-in integrity-observed wrapper around the immutable historical ReplayEngine.

The frozen baseline ReplayEngine is intentionally not edited. Instantiate this class
only when a run explicitly wants the additional pre-sort stream quality diagnostics.
The default policies retain duplicate/late events and therefore preserve event counts;
policy-based dropping must be explicitly configured.
"""
from __future__ import annotations

from typing import Iterator

from app.core.schema import CanonicalEvent
from app.streaming.quality_monitor import StreamQualityMonitor
from app.streaming.replay_engine import ReplayEngine


class ObservedReplayEngine(ReplayEngine):
    """Replay with bounded quality telemetry before the inherited event-time sort."""

    def __init__(self, config: dict | None = None):
        config = config or {}
        super().__init__(config)
        integrity_cfg = config.get("integrity_monitor", {}) or {}
        self.integrity_monitor_enabled = bool(
            integrity_cfg.get("enabled", config.get("integrity_monitor_enabled", True))
        )
        self.quality_monitor = StreamQualityMonitor(
            max_seen_event_ids=int(integrity_cfg.get("max_seen_event_ids", config.get("max_seen_event_ids", 100_000))),
            allowed_lateness_seconds=float(integrity_cfg.get("allowed_lateness_seconds", config.get("allowed_lateness_seconds", 0.0))),
            duplicate_policy=str(integrity_cfg.get("duplicate_policy", config.get("duplicate_policy", "keep"))),
            late_policy=str(integrity_cfg.get("late_policy", config.get("late_policy", "keep"))),
            invalid_event_policy=str(integrity_cfg.get("invalid_event_policy", config.get("invalid_event_policy", "error"))),
        )

    def replay(self, events: Iterator[CanonicalEvent]):
        if not self.integrity_monitor_enabled:
            yield from super().replay(events)
            return
        self.quality_monitor.reset()

        def observed_events():
            for event in events:
                if self.quality_monitor.observe(event):
                    yield event

        yield from super().replay(iter(observed_events()))

    def stats(self) -> dict:
        result = super().stats()
        result["integrity_monitor"] = (
            self.quality_monitor.snapshot()
            if self.integrity_monitor_enabled
            else {"status": "DISABLED"}
        )
        result["replay_engine_class"] = type(self).__name__
        return result

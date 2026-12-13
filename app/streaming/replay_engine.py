"""
Real-Time Replay Engine
=======================
Replays historical events as if they were arriving in real time.

Modes:
    FAST         : no sleep, emit windows as fast as possible
    REAL_TIME    : sleep proportional to original timing
    STEP_BY_STEP : emit one window per call to .step()

Guarantee:
    No future information leakage — events for window N are only released
    once window N-1 has been fully emitted.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Iterator, Optional

from app.core.schema import CanonicalEvent
from app.streaming.time_window import TimeWindow
from app.streaming.event_queue import EventQueue

logger = logging.getLogger(__name__)


class ReplayMode(str, Enum):
    FAST = "fast"
    REAL_TIME = "real_time"
    STEP_BY_STEP = "step_by_step"


class ReplayEngine:
    """
    Feeds events into the pipeline one TimeWindow at a time.

    Config (from settings.yaml -> stream):
        window_minutes  : int   (default 60)
        replay_speed    : str   ('fast' | 'real_time' | 'step_by_step')
        start_time      : str   (ISO format, optional)
        end_time        : str   (ISO format, optional)
        max_windows     : int   (optional safety limit)
    """

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.window_minutes = int(config.get("window_minutes", 60))
        self.window_seconds = self.window_minutes * 60

        mode_str = str(config.get("replay_speed", "fast")).lower()
        try:
            self.mode = ReplayMode(mode_str)
        except ValueError:
            logger.warning(f"Unknown replay mode '{mode_str}', using FAST")
            self.mode = ReplayMode.FAST

        self.start_time = self._parse_dt(config.get("start_time"))
        self.end_time = self._parse_dt(config.get("end_time"))
        self.max_windows = config.get("max_windows")

        # Stats
        self.windows_emitted = 0
        self.events_emitted = 0

    # ------------------------------------------------------------------
    @staticmethod
    def _parse_dt(value) -> Optional[datetime]:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value
        try:
            dt = datetime.fromisoformat(str(value))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            logger.warning(f"Could not parse datetime '{value}'")
            return None

    # ------------------------------------------------------------------
    def _align_to_window(self, ts: datetime) -> datetime:
        """Floor a timestamp to the start of its window."""
        epoch_seconds = int(ts.timestamp())
        aligned = (epoch_seconds // self.window_seconds) * self.window_seconds
        return datetime.fromtimestamp(aligned, tz=timezone.utc)

    # ------------------------------------------------------------------
    def replay(self, events: Iterator[CanonicalEvent]) -> Iterator[TimeWindow]:
        """
        Yield TimeWindow objects in chronological order.
        """
        # Load everything into a priority queue first
        queue = EventQueue()
        queue.push_many(events)

        if queue.is_empty():
            logger.warning("[ReplayEngine] No events to replay")
            return

        # Determine first window start
        first_event = queue.peek()
        assert first_event is not None
        first_ts = first_event.timestamp

        if self.start_time is not None:
            first_ts = max(first_ts, self.start_time)

        current_window_start = self._align_to_window(first_ts)
        current_window_end = current_window_start + timedelta(seconds=self.window_seconds)

        window_id = 0
        buffer: list[CanonicalEvent] = []
        wall_clock_start: Optional[float] = None
        first_window_ts: Optional[datetime] = None

        while not queue.is_empty():
            event = queue.pop()
            assert event is not None

            # Respect start_time filter
            if self.start_time and event.timestamp < self.start_time:
                continue

            # Stop if past end_time
            if self.end_time and event.timestamp > self.end_time:
                break

            # If event belongs to a later window, emit current buffer
            while event.timestamp >= current_window_end:
                window = TimeWindow(
                    window_id=window_id,
                    start_time=current_window_start,
                    end_time=current_window_end,
                    events=buffer,
                )

                self.windows_emitted += 1
                self.events_emitted += len(buffer)

                # --- REPLAY TIMING ---
                if self.mode == ReplayMode.FAST:
                    pass  # no sleep
                elif self.mode == ReplayMode.REAL_TIME:
                    if wall_clock_start is None:
                        wall_clock_start = time.time()
                        first_window_ts = current_window_start
                    target_elapsed = (
                        current_window_start - first_window_ts
                    ).total_seconds()
                    actual_elapsed = time.time() - wall_clock_start
                    sleep_for = target_elapsed - actual_elapsed
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                # STEP_BY_STEP -> handled by caller

                yield window

                # Advance window
                window_id += 1
                current_window_start = current_window_end
                current_window_end = (
                    current_window_start + timedelta(seconds=self.window_seconds)
                )
                buffer = []

                # Safety limit
                if self.max_windows and window_id >= self.max_windows:
                    logger.info("[ReplayEngine] max_windows reached, stopping")
                    return

            buffer.append(event)

        # Emit final partial window
        if buffer:
            window = TimeWindow(
                window_id=window_id,
                start_time=current_window_start,
                end_time=current_window_end,
                events=buffer,
            )
            self.windows_emitted += 1
            self.events_emitted += len(buffer)
            yield window

    # ------------------------------------------------------------------
    def stats(self) -> dict:
        return {
            "mode": self.mode.value,
            "window_minutes": self.window_minutes,
            "windows_emitted": self.windows_emitted,
            "events_emitted": self.events_emitted,
        }
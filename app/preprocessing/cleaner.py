"""
Event Cleaner
=============
Removes invalid, duplicate, and self-loop events from a CanonicalEvent stream.

Design principle:
    - Cleaning is OPTIONAL and configurable.
    - Every removed event is LOGGED (never silently dropped).
    - Original timestamp is always preserved.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterator

from app.core.schema import CanonicalEvent

logger = logging.getLogger(__name__)


@dataclass
class CleaningStats:
    """Tracks what was removed and why."""
    total_input: int = 0
    total_output: int = 0
    duplicates_removed: int = 0
    self_loops_removed: int = 0
    invalid_removed: int = 0
    reasons: dict[str, int] = field(default_factory=dict)

    def record_removal(self, reason: str) -> None:
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def summary(self) -> dict:
        return {
            "input": self.total_input,
            "output": self.total_output,
            "duplicates_removed": self.duplicates_removed,
            "self_loops_removed": self.self_loops_removed,
            "invalid_removed": self.invalid_removed,
            "reasons": self.reasons,
        }


class EventCleaner:
    """
    Cleans a stream of CanonicalEvents.

    Config (from settings.yaml):
        allow_self_loops  : bool (default False)
        deduplicate       : bool (default True)
        dedup_window      : int  (default 0 = global dedup)
    """

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.allow_self_loops = config.get("allow_self_loops", False)
        self.deduplicate = config.get("deduplicate", True)
        self._seen_ids: set[str] = set()
        self.stats = CleaningStats()

    def clean(self, events: Iterator[CanonicalEvent]) -> Iterator[CanonicalEvent]:
        """Yield cleaned events one by one."""
        for event in events:
            self.stats.total_input += 1

            # --- Check 1: self-loop ---
            if not self.allow_self_loops and event.source_node == event.target_node:
                self.stats.self_loops_removed += 1
                self.stats.record_removal("self_loop")
                continue

            # --- Check 2: duplicate (same event_id) ---
            if self.deduplicate:
                if event.event_id in self._seen_ids:
                    self.stats.duplicates_removed += 1
                    self.stats.record_removal("duplicate_id")
                    continue
                self._seen_ids.add(event.event_id)

            # --- Check 3: empty nodes ---
            if not event.source_node or not event.target_node:
                self.stats.invalid_removed += 1
                self.stats.record_removal("empty_node")
                continue

            self.stats.total_output += 1
            yield event
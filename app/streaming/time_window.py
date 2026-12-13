"""
TimeWindow
==========
A discrete time bucket containing events for one interval.

Example:
    TimeWindow(start=10:00, end=11:00, events=[...])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.core.schema import CanonicalEvent


@dataclass
class TimeWindow:
    window_id: int
    start_time: datetime
    end_time: datetime
    events: list[CanonicalEvent] = field(default_factory=list)

    # ------- convenience properties -------
    @property
    def duration_seconds(self) -> float:
        return (self.end_time - self.start_time).total_seconds()

    @property
    def event_count(self) -> int:
        return len(self.events)

    def unique_nodes(self) -> set[str]:
        nodes: set[str] = set()
        for e in self.events:
            nodes.add(e.source_node)
            nodes.add(e.target_node)
        return nodes

    def interaction_breakdown(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in self.events:
            counts[e.interaction_type] = counts.get(e.interaction_type, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "event_count": self.event_count,
            "unique_nodes": len(self.unique_nodes()),
            "interactions": self.interaction_breakdown(),
        }

    def __repr__(self) -> str:
        return (
            f"TimeWindow(id={self.window_id}, "
            f"{self.start_time.isoformat()} → {self.end_time.isoformat()}, "
            f"events={self.event_count})"
        )
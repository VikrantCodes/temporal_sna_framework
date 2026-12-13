"""
GraphSnapshot
=============
Represents one graph state at a given point in time.

Two modes:
    'cumulative' : all events up to end_time
    'window'     : only events inside [start_time, end_time)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import networkx as nx


@dataclass
class GraphSnapshot:
    window_id: int
    start_time: datetime
    end_time: datetime
    mode: str                          # 'cumulative' or 'window'
    graph: nx.DiGraph
    event_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------- convenience -------
    @property
    def num_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self.graph.number_of_edges()

    @property
    def duration_seconds(self) -> float:
        return (self.end_time - self.start_time).total_seconds()

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "mode": self.mode,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "event_count": self.event_count,
        }

    def __repr__(self) -> str:
        return (
            f"GraphSnapshot(id={self.window_id}, mode={self.mode}, "
            f"nodes={self.num_nodes}, edges={self.num_edges}, "
            f"events={self.event_count})"
        )
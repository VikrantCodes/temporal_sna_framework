"""
FeatureVector
=============
The per-window feature container.

All scalar features live in `scalars` under a flat namespace:
    net_<name>         -> current window value
    delta_<name>       -> change vs previous window
    roll_mean_<name>   -> rolling mean (past-only)
    roll_std_<name>    -> rolling std (past-only)
    z_<name>           -> z-score vs rolling baseline

node_deltas stores top-K changed nodes.
meta stores window metadata (num_nodes, num_edges, mode).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any


@dataclass
class FeatureVector:
    window_id: int
    start_time: datetime
    end_time: datetime
    scalars: dict[str, float] = field(default_factory=dict)
    node_deltas: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_flat_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            **self.scalars,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "scalars": self.scalars,
            "node_deltas": self.node_deltas,
            "meta": self.meta,
        }

    def __repr__(self) -> str:
        return (
            f"FeatureVector(w={self.window_id}, "
            f"num_scalars={len(self.scalars)}, "
            f"top_nodes={len(self.node_deltas)})"
        )
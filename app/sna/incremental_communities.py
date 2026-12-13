"""Stateful event ingestion with periodic community recomputation.

This is not an incremental Leiden/Louvain optimizer: edge updates are incremental,
while community assignments are recomputed on a graph snapshot every N events.
"""
from __future__ import annotations

from typing import Any
import networkx as nx


class IncrementalCommunityTracker:
    def __init__(self, *, refresh_every: int = 100, algorithm: str = "louvain", seed: int = 42, resolution: float = 1.0):
        if int(refresh_every) < 1:
            raise ValueError("refresh_every must be >= 1")
        self.refresh_every = int(refresh_every)
        self.algorithm = str(algorithm).lower()
        self.seed = int(seed)
        self.resolution = float(resolution)
        self.graph = nx.DiGraph()
        self.events_seen = 0
        self.refreshes = 0
        self.node_to_community: dict[Any, int] = {}
        self.last_status = "not_computed"
        self.last_warning: str | None = None

    def update(self, source: Any, target: Any, *, weight: float = 1.0) -> dict[str, Any]:
        if source is None or target is None:
            raise ValueError("source and target are required")
        u, v = str(source), str(target)
        self.graph.add_edge(u, v, weight=float(weight))
        self.events_seen += 1
        refreshed = self.events_seen % self.refresh_every == 0
        if refreshed:
            self.refresh()
        return self.summary(refreshed=refreshed)

    def refresh(self) -> dict[str, Any]:
        if self.algorithm == "leiden":
            try:
                from app.sna.leiden_adapter import detect_leiden_communities
                report = detect_leiden_communities(self.graph, resolution=self.resolution, seed=self.seed)
            except Exception as exc:
                self.last_status = "unavailable"
                self.last_warning = f"{type(exc).__name__}: {exc}"
                self.refreshes += 1
                return self.summary(refreshed=True)
        else:
            from app.sna.communities import detect_communities
            result = detect_communities(self.graph, {"algorithm": "louvain", "resolution": self.resolution, "seed": self.seed})
            report = {"status": "complete", "node_to_community": result.node_to_community, "algorithm": result.algorithm, "warnings": result.warnings}
        self.refreshes += 1
        self.last_status = str(report.get("status", "unknown"))
        self.node_to_community = dict(report.get("node_to_community") or {})
        warnings = report.get("warnings") or []
        self.last_warning = ";".join(map(str, warnings)) if warnings else None
        return self.summary(refreshed=True)

    def summary(self, *, refreshed: bool = False) -> dict[str, Any]:
        return {
            "events_seen": self.events_seen,
            "nodes": self.graph.number_of_nodes(), "edges": self.graph.number_of_edges(),
            "refreshes": self.refreshes, "last_status": self.last_status,
            "algorithm_requested": self.algorithm,
            "algorithm_semantics": "incremental edge ingestion with periodic full graph community recomputation; not an incremental community optimization algorithm",
            "refresh_every": self.refresh_every, "refreshed_this_event": bool(refreshed),
            "assigned_nodes": len(self.node_to_community), "warning": self.last_warning,
        }

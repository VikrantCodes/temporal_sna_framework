"""
SNA Engine
==========
Orchestrator: takes a GraphSnapshot and returns a full SNAFeatures object.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Iterable, Iterator

from app.graph.graph_state import GraphSnapshot
from app.sna.network_metrics import NetworkMetrics, compute_network_metrics
from app.sna.node_metrics import NodeMetrics, compute_node_metrics
from app.sna.communities import CommunityResult, detect_communities

logger = logging.getLogger(__name__)


@dataclass
class SNAFeatures:
    window_id: int
    mode: str
    start_time: datetime
    end_time: datetime
    num_nodes: int
    num_edges: int

    network: NetworkMetrics
    nodes: NodeMetrics
    communities: CommunityResult

    total_compute_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "mode": self.mode,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "network": self.network.to_dict(),
            "communities": self.communities.to_dict(),
            "total_compute_time_ms": round(self.total_compute_time_ms, 3),
        }

    def short_summary(self) -> str:
        return (
            f"[w{self.window_id:03d}] "
            f"n={self.num_nodes:5d} e={self.num_edges:5d} "
            f"dens={self.network.density:.4f} "
            f"avg_deg={self.network.avg_degree:.2f} "
            f"clust={self.network.avg_clustering:.3f} "
            f"mod={self.communities.modularity:.3f} "
            f"comms={self.communities.num_communities:3d}"
        )


class SNAEngine:
    """
    Compute SNA features on a stream of GraphSnapshots.

    Config (from settings.yaml -> sna):
        metrics:      {...}
        communities:  {...}
    """

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.metrics_config = config.get("metrics", {})
        self.communities_config = config.get("communities", {})

    def compute(self, snapshot: GraphSnapshot) -> SNAFeatures:
        started = time.perf_counter()

        G = snapshot.graph

        network = compute_network_metrics(G, self.metrics_config)
        nodes = compute_node_metrics(G, self.metrics_config)
        communities = detect_communities(G, self.communities_config)

        elapsed = (time.perf_counter() - started) * 1000

        return SNAFeatures(
            window_id=snapshot.window_id,
            mode=snapshot.mode,
            start_time=snapshot.start_time,
            end_time=snapshot.end_time,
            num_nodes=snapshot.num_nodes,
            num_edges=snapshot.num_edges,
            network=network,
            nodes=nodes,
            communities=communities,
            total_compute_time_ms=elapsed,
        )

    def run(
        self, snapshots: Iterable[GraphSnapshot]
    ) -> Iterator[SNAFeatures]:
        for snap in snapshots:
            yield self.compute(snap)
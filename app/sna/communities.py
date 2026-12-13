"""
Community Detection
===================
Louvain community detection on the undirected view of the graph.

Uses networkx.algorithms.community.louvain_communities (NetworkX >= 3.0).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
from networkx.algorithms.community import (
    louvain_communities,
    modularity as nx_modularity,
)

logger = logging.getLogger(__name__)


@dataclass
class CommunityResult:
    algorithm: str = "louvain"
    num_communities: int = 0
    community_sizes: list[int] = field(default_factory=list)
    largest_community_size: int = 0
    community_size_entropy: float = 0.0
    modularity: float = 0.0
    node_to_community: dict[str, int] = field(default_factory=dict)
    compute_time_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "num_communities": self.num_communities,
            "community_sizes": self.community_sizes,
            "largest_community_size": self.largest_community_size,
            "community_size_entropy": round(self.community_size_entropy, 4),
            "modularity": round(self.modularity, 6),
            "compute_time_ms": self.compute_time_ms,
            "warnings": self.warnings,
        }


def _entropy(sizes: list[int]) -> float:
    if not sizes:
        return 0.0
    total = sum(sizes)
    if total == 0:
        return 0.0
    h = 0.0
    for s in sizes:
        if s > 0:
            p = s / total
            h -= p * math.log(p)
    return h


def detect_communities(G: nx.Graph, config: dict | None = None) -> CommunityResult:
    """
    Detect communities with Louvain.

    Config:
        resolution : float  (default 1.0; higher -> more communities)
        seed       : int    (default 42)
    """
    config = config or {}
    resolution = float(config.get("resolution", 1.0))
    seed = int(config.get("seed", 42))

    result = CommunityResult()
    started = time.perf_counter()

    if G.number_of_nodes() < 2:
        result.warnings.append("too_few_nodes_for_community_detection")
        result.compute_time_ms = (time.perf_counter() - started) * 1000
        return result

    # Louvain works on undirected graphs
    G_und = G.to_undirected() if G.is_directed() else G

    try:
        communities = louvain_communities(
            G_und, resolution=resolution, seed=seed
        )
    except Exception as e:
        result.warnings.append(f"louvain_failed: {e}")
        result.compute_time_ms = (time.perf_counter() - started) * 1000
        return result

    # Map node -> community id
    node_to_community: dict[str, int] = {}
    sizes: list[int] = []
    for cid, members in enumerate(communities):
        sizes.append(len(members))
        for node in members:
            node_to_community[node] = cid

    result.node_to_community = node_to_community
    result.num_communities = len(communities)
    result.community_sizes = sorted(sizes, reverse=True)
    result.largest_community_size = max(sizes) if sizes else 0
    result.community_size_entropy = _entropy(sizes)

    try:
        result.modularity = nx_modularity(G_und, communities)
    except Exception as e:
        result.warnings.append(f"modularity_failed: {e}")

    result.compute_time_ms = (time.perf_counter() - started) * 1000
    return result
"""
Network-Level SNA Metrics
=========================
Computes graph-level structural metrics on a directed or undirected graph.
All metrics are optional and configurable.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, asdict, field
from typing import Any, Optional

import networkx as nx

logger = logging.getLogger(__name__)


@dataclass
class NetworkMetrics:
    # --- size ---
    num_nodes: int = 0
    num_edges: int = 0
    density: float = 0.0
    avg_degree: float = 0.0
    max_degree: int = 0

    # --- connectivity ---
    num_components: int = 0
    giant_component_size: int = 0
    giant_component_ratio: float = 0.0

    # --- path (only on giant component, only if small enough) ---
    avg_path_length: Optional[float] = None
    diameter: Optional[int] = None

    # --- clustering ---
    avg_clustering: float = 0.0
    transitivity: float = 0.0

    # --- weight ---
    total_weight: float = 0.0
    avg_edge_weight: float = 0.0

    # --- timing ---
    compute_time_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_network_metrics(G: nx.Graph, config: dict | None = None) -> NetworkMetrics:
    """
    Compute network-level metrics.

    Config:
        compute_path_length   : bool  (default True)
        max_path_length_nodes : int   (default 3000)
    """
    config = config or {}
    compute_path_length = config.get("compute_path_length", True)
    max_pl_nodes = int(config.get("max_path_length_nodes", 3000))

    m = NetworkMetrics()
    started = time.perf_counter()

    if G.number_of_nodes() == 0:
        m.compute_time_ms = (time.perf_counter() - started) * 1000
        return m

    # --- size ---
    m.num_nodes = G.number_of_nodes()
    m.num_edges = G.number_of_edges()
    try:
        m.density = nx.density(G)
    except Exception:
        m.density = 0.0

    degrees = dict(G.degree())
    if degrees:
        m.avg_degree = sum(degrees.values()) / len(degrees)
        m.max_degree = max(degrees.values())

    # --- connectivity (undirected view) ---
    G_und = G.to_undirected() if G.is_directed() else G
    try:
        comps = list(nx.connected_components(G_und))
        m.num_components = len(comps)
        if comps:
            giant = max(comps, key=len)
            m.giant_component_size = len(giant)
            m.giant_component_ratio = len(giant) / m.num_nodes

            # --- path length (guarded) ---
            if compute_path_length and len(giant) <= max_pl_nodes and len(giant) > 1:
                try:
                    sub = G_und.subgraph(giant)
                    m.avg_path_length = nx.average_shortest_path_length(sub)
                    m.diameter = nx.diameter(sub)
                except Exception as e:
                    m.warnings.append(f"path_length_failed: {e}")
            elif compute_path_length:
                m.warnings.append(
                    f"path_length_skipped (giant={len(giant)} > {max_pl_nodes})"
                )
    except Exception as e:
        m.warnings.append(f"connectivity_failed: {e}")

    # --- clustering ---
    try:
        if m.num_nodes > 1:
            m.avg_clustering = nx.average_clustering(G_und)
            m.transitivity = nx.transitivity(G_und)
    except Exception as e:
        m.warnings.append(f"clustering_failed: {e}")

    # --- weight ---
    try:
        weights = [d.get("weight", 1.0) for _, _, d in G.edges(data=True)]
        if weights:
            m.total_weight = sum(weights)
            m.avg_edge_weight = m.total_weight / len(weights)
    except Exception:
        pass

    m.compute_time_ms = (time.perf_counter() - started) * 1000
    return m
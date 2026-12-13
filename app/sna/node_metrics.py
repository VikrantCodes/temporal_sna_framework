"""
Node-Level SNA Metrics — respects compute_betweenness=false.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import networkx as nx


@dataclass
class NodeMetrics:
    degree: dict[str, int] = field(default_factory=dict)
    weighted_degree: dict[str, float] = field(default_factory=dict)
    betweenness: dict[str, float] = field(default_factory=dict)
    closeness: dict[str, float] = field(default_factory=dict)
    pagerank: dict[str, float] = field(default_factory=dict)
    compute_time_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def top_by(self, metric: str, k: int = 10) -> list[tuple[str, float]]:
        data = getattr(self, metric, {})
        return sorted(data.items(), key=lambda x: x[1], reverse=True)[:k]

    def to_dict(self) -> dict[str, Any]:
        return {
            "degree": self.degree,
            "weighted_degree": self.weighted_degree,
            "betweenness": self.betweenness,
            "closeness": self.closeness,
            "pagerank": self.pagerank,
            "compute_time_ms": self.compute_time_ms,
            "warnings": self.warnings,
        }


def compute_node_metrics(G: nx.Graph, config: dict | None = None) -> NodeMetrics:
    config = config or {}
    compute_bet = config.get("compute_betweenness", True)
    bet_k = int(config.get("betweenness_k", 50))
    compute_clo = config.get("compute_closeness", False)
    compute_pr = config.get("compute_pagerank", True)

    m = NodeMetrics()
    started = time.perf_counter()

    if G.number_of_nodes() == 0:
        m.compute_time_ms = (time.perf_counter() - started) * 1000
        return m

    m.degree = dict(G.degree())

    try:
        m.weighted_degree = {
            n: sum(d.get("weight", 1.0) for _, _, d in G.out_edges(n, data=True))
            for n in G.nodes
        }
    except Exception:
        pass

    if compute_bet and G.number_of_nodes() >= 3:
        try:
            n = G.number_of_nodes()
            k = min(bet_k, n) if bet_k > 0 else None
            m.betweenness = nx.betweenness_centrality(
                G, k=k, normalized=True, seed=42 if k else None
            )
        except Exception as e:
            m.warnings.append(f"betweenness_failed: {e}")
    else:
        m.warnings.append("betweenness_disabled")

    if compute_clo and G.number_of_nodes() >= 2:
        try:
            m.closeness = nx.closeness_centrality(G)
        except Exception as e:
            m.warnings.append(f"closeness_failed: {e}")

    if compute_pr and G.number_of_nodes() > 0:
        try:
            m.pagerank = nx.pagerank(G, alpha=0.85, max_iter=100)
        except Exception as e:
            m.warnings.append(f"pagerank_failed: {e}")

    m.compute_time_ms = (time.perf_counter() - started) * 1000
    return m
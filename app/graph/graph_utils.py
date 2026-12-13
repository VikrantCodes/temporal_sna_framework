"""
Graph Utilities
===============
Lightweight helpers for inspecting a graph without running full SNA.
Useful for verification and quick diagnostics.
"""

from __future__ import annotations

import networkx as nx


def graph_summary(G: nx.DiGraph) -> dict:
    """Return a compact summary of a graph."""
    if G.number_of_nodes() == 0:
        return {"nodes": 0, "edges": 0, "density": 0.0, "self_loops": 0}

    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": round(nx.density(G), 6),
        "self_loops": nx.number_of_selfloops(G),
        "is_directed": G.is_directed(),
        "is_weighted": any(
            "weight" in data for _, _, data in G.edges(data=True)
        ),
    }


def interaction_type_breakdown(G: nx.DiGraph) -> dict[str, int]:
    """Aggregate interaction type counts across all edges."""
    totals: dict[str, int] = {}
    for _, _, data in G.edges(data=True):
        for itype, count in (data.get("interaction_types") or {}).items():
            totals[itype] = totals.get(itype, 0) + count
    return totals


def top_nodes_by_degree(G: nx.DiGraph, k: int = 10) -> list[tuple[str, int]]:
    """Return top-k nodes by total degree."""
    degrees = dict(G.degree())
    return sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:k]


def top_nodes_by_weighted_degree(
    G: nx.DiGraph, k: int = 10
) -> list[tuple[str, float]]:
    """Return top-k nodes by weighted out-strength."""
    if G.number_of_nodes() == 0:
        return []
    strengths = {
        n: sum(d.get("weight", 1.0) for _, _, d in G.out_edges(n, data=True))
        for n in G.nodes
    }
    return sorted(strengths.items(), key=lambda x: x[1], reverse=True)[:k]


def edge_metadata_example(G: nx.DiGraph) -> dict | None:
    """Return the metadata of the first edge (for debugging)."""
    for u, v, data in G.edges(data=True):
        return {"source": u, "target": v, **data}
    return None
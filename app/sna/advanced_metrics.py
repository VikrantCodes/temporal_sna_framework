"""Bounded directed-network metrics used by bot/coordinated-behaviour studies.

Exact triangle/k-core metrics are size-gated; this module never silently presents
an omitted metric as zero. The functions operate on a single snapshot.
"""
from __future__ import annotations
import time
import networkx as nx


def compute_advanced_metrics(G: nx.Graph, *, exact_limit: int = 5000) -> dict:
    started = time.perf_counter()
    directed = G if G.is_directed() else nx.DiGraph(G)
    undirected = G.to_undirected() if G.is_directed() else G
    n, m = G.number_of_nodes(), G.number_of_edges()
    reciprocity = None
    if G.is_directed() and m:
        reciprocity = float(nx.reciprocity(G) or 0.0)
    elif not G.is_directed() and m:
        reciprocity = 1.0
    out_degrees = [d for _, d in G.out_degree()] if G.is_directed() else [d for _, d in G.degree()]
    in_degrees = [d for _, d in G.in_degree()] if G.is_directed() else out_degrees
    result = {
        "num_nodes": n, "num_edges": m,
        "reciprocity": reciprocity,
        "mean_in_degree": float(sum(in_degrees) / n) if n else 0.0,
        "max_in_degree": int(max(in_degrees, default=0)),
        "mean_out_degree": float(sum(out_degrees) / n) if n else 0.0,
        "max_out_degree": int(max(out_degrees, default=0)),
        "k_core_max": None, "triangle_count": None, "triangle_density": None,
        "exact_structure_metrics_available": False,
        "exact_structure_skip_reason": None,
        "compute_time_ms": 0.0,
    }
    if n <= exact_limit:
        try:
            simple = nx.Graph(undirected)
            simple.remove_edges_from(nx.selfloop_edges(simple))
            core = nx.core_number(simple) if simple.number_of_nodes() else {}
            tri = nx.triangles(simple) if simple.number_of_nodes() else {}
            triangles = int(sum(tri.values()) // 3)
            possible = (n * (n - 1) * (n - 2)) / 6
            result.update(k_core_max=max(core.values(), default=0), triangle_count=triangles,
                          triangle_density=float(triangles / possible) if possible else 0.0,
                          exact_structure_metrics_available=True)
        except Exception as exc:
            result["exact_structure_skip_reason"] = f"metric_error:{type(exc).__name__}:{exc}"
    else:
        result["exact_structure_skip_reason"] = f"node_limit:{n}>{exact_limit}"
    result["compute_time_ms"] = (time.perf_counter() - started) * 1000.0
    return result


def node_reciprocity(G: nx.DiGraph) -> dict[str, float]:
    """Per-node reciprocal-neighbour ratio; isolates receive 0.0."""
    if not G.is_directed():
        return {str(n): 1.0 if G.degree(n) else 0.0 for n in G.nodes()}
    output = {}
    for node in G.nodes():
        nbrs = set(G.successors(node)) | set(G.predecessors(node))
        output[str(node)] = (sum(1 for other in nbrs if G.has_edge(node, other) and G.has_edge(other, node)) / len(nbrs)) if nbrs else 0.0
    return output

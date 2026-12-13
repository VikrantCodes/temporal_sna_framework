"""Optional Leiden community detection adapter.

Requires optional ``igraph`` and ``leidenalg`` packages. It never silently
reports Louvain results as Leiden results when dependencies are unavailable.
"""
from __future__ import annotations
from typing import Any
import networkx as nx


def detect_leiden_communities(graph: nx.Graph, *, resolution: float = 1.0, seed: int = 42) -> dict[str, Any]:
    try:
        import igraph as ig
        import leidenalg
    except ImportError as exc:
        return {"status": "unavailable_optional_dependency", "algorithm": "leiden_unavailable", "node_to_community": {}, "warnings": [f"Install igraph and leidenalg to run Leiden: {exc}"]}
    nodes = list(graph.nodes())
    if len(nodes) < 2:
        return {"status": "insufficient_nodes", "algorithm": "leiden", "node_to_community": {}, "warnings": ["at_least_two_nodes_required"]}
    index = {node: i for i, node in enumerate(nodes)}
    undirected = graph.to_undirected(as_view=False) if graph.is_directed() else graph
    edges = [(index[u], index[v]) for u, v in undirected.edges() if u != v]
    ig_graph = ig.Graph(n=len(nodes), edges=edges, directed=False)
    weights = []
    for u, v in undirected.edges():
        if u == v:
            continue
        weights.append(float(undirected.get_edge_data(u, v, {}).get("weight", 1.0)))
    partition = leidenalg.find_partition(
        ig_graph, leidenalg.RBConfigurationVertexPartition,
        weights=weights if weights else None,
        resolution_parameter=float(resolution), seed=int(seed),
    )
    node_to_community = {nodes[i]: int(cid) for cid, members in enumerate(partition) for i in members}
    return {"status": "complete", "algorithm": "leiden", "node_to_community": node_to_community,
            "modularity": float(partition.modularity), "n_communities": len(partition), "warnings": []}

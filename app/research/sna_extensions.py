"""Additive research-only structural and temporal SNA features.

This module never edits the frozen SNA implementation. It computes a sidecar
feature table from the same graph snapshots and already-computed SNA features.
The sidecar is audit-ready and may be enabled as model input in a separately
versioned research experiment.
"""
from __future__ import annotations

import math
import warnings
from typing import Any

import networkx as nx
import numpy as np

try:
    from sklearn.metrics import adjusted_rand_score
except Exception:  # optional fallback keeps the baseline usable
    adjusted_rand_score = None


class ExtendedSNAExtractor:
    VERSION = "extended_sna_v1"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", False))
        self.max_assortativity_nodes = int(self.config.get("max_assortativity_nodes", 5000))
        self.max_exact_nodes = int(self.config.get("max_exact_nodes", 2500))
        self.max_exact_edges = int(self.config.get("max_exact_edges", 50000))
        self.max_bridge_nodes = int(self.config.get("max_bridge_nodes", 5000))
        self._previous_nodes: set[Any] | None = None
        self._previous_edges: set[tuple[Any, Any]] | None = None
        self._previous_communities: dict[Any, int] | None = None
        self._previous_pagerank: dict[Any, float] | None = None
        self._previous_density: float | None = None

    def compute(self, snapshot, sna_features) -> dict[str, Any]:
        graph = snapshot.graph
        directed = graph.is_directed()
        node_count = graph.number_of_nodes()
        edge_count = graph.number_of_edges()
        node_ids = set(graph.nodes())
        edge_ids = {
            (u, v) if directed or repr(u) <= repr(v) else (v, u)
            for u, v in graph.edges()
            if u != v
        }
        undirected = graph.to_undirected(as_view=False) if directed else graph.copy()
        undirected.remove_edges_from(list(nx.selfloop_edges(undirected)))
        degree_values = np.asarray([d for _, d in undirected.degree()], dtype=float)
        pr_values = np.asarray(list((sna_features.nodes.pagerank or {}).values()), dtype=float)
        bet_values = np.asarray(list((sna_features.nodes.betweenness or {}).values()), dtype=float)

        row: dict[str, Any] = {
            "window_id": int(snapshot.window_id),
            "ext_sna_version": self.VERSION,
            "ext_num_self_loops": int(nx.number_of_selfloops(graph)),
            "ext_degree_gini": _gini(degree_values),
            "ext_degree_p95": _percentile(degree_values, 95),
            "ext_degree_max_to_mean": _safe_ratio(float(degree_values.max()) if len(degree_values) else 0.0,
                                                   float(degree_values.mean()) if len(degree_values) else 0.0),
            "ext_pagerank_entropy": _normalized_entropy(pr_values),
            "ext_betweenness_p95": _percentile(bet_values, 95),
            "ext_k_core_max": 0.0,
            "ext_reciprocity": 0.0,
            "ext_degree_assortativity": 0.0,
            "ext_triangle_count": 0.0,
            "ext_triangle_density": 0.0,
            "ext_bridge_count": None,
            "ext_bridge_edge_fraction": None,
            "ext_bridge_metrics_available": int(node_count <= self.max_bridge_nodes),
            "ext_exact_structure_metrics_available": int(
                node_count <= self.max_exact_nodes and edge_count <= self.max_exact_edges
            ),
            "ext_node_churn_rate": 0.0,
            "ext_edge_churn_rate": 0.0,
            "ext_node_persistence_rate": 0.0,
            "ext_edge_persistence_rate": 0.0,
            "ext_temporal_two_edge_motif_count": 0.0,
            "ext_community_ari_previous": 0.0,
            "ext_community_count_delta_previous": 0.0,
            "ext_pagerank_l1_delta_previous": 0.0,
            "ext_density_delta_previous": 0.0,
            "ext_node_birth_count": 0,
            "ext_node_death_count": 0,
            "ext_edge_birth_count": 0,
            "ext_edge_death_count": 0,
        }

        if not row["ext_exact_structure_metrics_available"]:
            # Missing is not the same as an observed zero; the availability flag
            # remains explicit when downstream matrices impute non-finite values.
            row["ext_k_core_max"] = None
            row["ext_triangle_count"] = None
            row["ext_triangle_density"] = None
        if node_count <= self.max_bridge_nodes:
            try:
                row["ext_bridge_count"] = float(sum(1 for _ in nx.bridges(undirected)))
                row["ext_bridge_edge_fraction"] = float(row["ext_bridge_count"] / max(undirected.number_of_edges(), 1))
                row["ext_bridge_metrics_available"] = 1
            except Exception:
                row["ext_bridge_count"] = None
                row["ext_bridge_edge_fraction"] = None
                row["ext_bridge_metrics_available"] = 0
        if node_count and row["ext_exact_structure_metrics_available"]:
            try:
                core = nx.core_number(undirected) if undirected.number_of_edges() else {n: 0 for n in undirected.nodes()}
                row["ext_k_core_max"] = float(max(core.values(), default=0))
            except Exception:
                row["ext_exact_structure_metrics_available"] = 0
            try:
                triangles_by_node = nx.triangles(undirected)
                triangles = int(sum(triangles_by_node.values()) // 3)
                row["ext_triangle_count"] = float(triangles)
                possible = node_count * (node_count - 1) * (node_count - 2) / 6
                row["ext_triangle_density"] = float(triangles / possible) if possible > 0 else 0.0
            except Exception:
                row["ext_exact_structure_metrics_available"] = 0

        if directed and edge_count:
            edge_set = {(u, v) for u, v in graph.edges() if u != v}
            reciprocal_directed_edges = sum(1 for u, v in edge_set if (v, u) in edge_set)
            row["ext_reciprocity"] = float(reciprocal_directed_edges / max(len(edge_set), 1))
        elif not directed and edge_count:
            row["ext_reciprocity"] = 1.0

        if node_count >= 3 and node_count <= self.max_assortativity_nodes and undirected.number_of_edges():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    value = nx.degree_assortativity_coefficient(undirected)
                if np.isfinite(value):
                    row["ext_degree_assortativity"] = float(value)
            except Exception:
                pass

        communities = dict(getattr(sna_features.communities, "node_to_community", {}) or {})
        pagerank_map = dict(getattr(sna_features.nodes, "pagerank", {}) or {})
        if self._previous_nodes is not None:
            union_nodes = self._previous_nodes | node_ids
            row["ext_node_churn_rate"] = _safe_ratio(len(self._previous_nodes ^ node_ids), len(union_nodes))
            common_nodes = self._previous_nodes & node_ids
            row["ext_node_birth_count"] = len(node_ids - self._previous_nodes)
            row["ext_node_death_count"] = len(self._previous_nodes - node_ids)
            row["ext_node_persistence_rate"] = _safe_ratio(len(common_nodes), len(self._previous_nodes | node_ids))
            union_edges = self._previous_edges | edge_ids if self._previous_edges is not None else edge_ids
            old_edges = self._previous_edges or set()
            persistent_edges = old_edges & edge_ids
            row["ext_edge_churn_rate"] = _safe_ratio(len(old_edges ^ edge_ids), len(union_edges))
            row["ext_edge_persistence_rate"] = _safe_ratio(len(persistent_edges), len(union_edges))
            row["ext_edge_birth_count"] = len(edge_ids - old_edges)
            row["ext_edge_death_count"] = len(old_edges - edge_ids)
            # Temporal two-edge motifs: a previous-window edge and a current-
            # window edge meeting at one node, with the same edge excluded.
            prev_degree: dict[Any, int] = {}
            curr_degree: dict[Any, int] = {}
            for u, v in old_edges:
                prev_degree[u] = prev_degree.get(u, 0) + 1
                prev_degree[v] = prev_degree.get(v, 0) + 1
            for u, v in edge_ids:
                curr_degree[u] = curr_degree.get(u, 0) + 1
                curr_degree[v] = curr_degree.get(v, 0) + 1
            shared_center_pairs = sum(prev_degree.get(n, 0) * curr_degree.get(n, 0) for n in set(prev_degree) | set(curr_degree))
            row["ext_temporal_two_edge_motif_count"] = float(max(0, shared_center_pairs - 2 * len(persistent_edges)))
            current_density = float(sna_features.network.density)
            row["ext_density_delta_previous"] = current_density - float(self._previous_density or 0.0)
            row["ext_community_count_delta_previous"] = float(
                len(set(communities.values())) - len(set((self._previous_communities or {}).values()))
            )
            if self._previous_pagerank is not None:
                shared_pr_nodes = set(pagerank_map) & set(self._previous_pagerank)
                if shared_pr_nodes:
                    row["ext_pagerank_l1_delta_previous"] = float(sum(
                        abs(float(pagerank_map[n]) - float(self._previous_pagerank[n]))
                        for n in shared_pr_nodes
                    ))
            if adjusted_rand_score is not None and self._previous_communities is not None:
                common = sorted(set(communities) & set(self._previous_communities), key=repr)
                if len(common) >= 2:
                    row["ext_community_ari_previous"] = float(adjusted_rand_score(
                        [self._previous_communities[n] for n in common],
                        [communities[n] for n in common],
                    ))

        self._previous_nodes = node_ids
        self._previous_edges = edge_ids
        self._previous_communities = communities
        self._previous_pagerank = {n: float(v) for n, v in pagerank_map.items()}
        self._previous_density = float(sna_features.network.density)
        return row

    def run(self, snapshots, sna_features) -> list[dict[str, Any]]:
        if len(snapshots) != len(sna_features):
            raise ValueError("snapshots and sna_features must have the same length")
        return [self.compute(snap, sna) for snap, sna in zip(snapshots, sna_features)]


def feature_inventory() -> list[dict[str, str]]:
    """Complete registry for every column emitted by ``compute`` except IDs/version."""
    return [
        {"name": "ext_num_self_loops", "family": "graph_hygiene", "meaning": "number of self-loop edges in the original snapshot"},
        {"name": "ext_degree_gini", "family": "node_distribution", "meaning": "inequality of undirected degree distribution"},
        {"name": "ext_degree_p95", "family": "node_distribution", "meaning": "95th percentile undirected degree"},
        {"name": "ext_degree_max_to_mean", "family": "node_distribution", "meaning": "maximum-to-mean undirected degree ratio"},
        {"name": "ext_pagerank_entropy", "family": "node_distribution", "meaning": "normalized entropy of PageRank mass"},
        {"name": "ext_betweenness_p95", "family": "node_distribution", "meaning": "95th percentile of already-computed node betweenness values"},
        {"name": "ext_k_core_max", "family": "core_structure", "meaning": "maximum k-core index when exact-structure size limits allow computation"},
        {"name": "ext_reciprocity", "family": "directed_structure", "meaning": "fraction of directed edges that have a reverse edge; undirected snapshots are assigned 1 when nonempty"},
        {"name": "ext_degree_assortativity", "family": "mixing", "meaning": "degree assortativity on the undirected view, computed only below the configured node limit"},
        {"name": "ext_triangle_count", "family": "motif", "meaning": "number of undirected triangles, computed only below configured exact-metric size limits"},
        {"name": "ext_triangle_density", "family": "motif", "meaning": "triangles divided by all possible node triples, computed only below configured exact-metric size limits"},
        {"name": "ext_bridge_count", "family": "bridge_structure", "meaning": "number of bridge edges in the self-loop-free undirected view; missing above configured node limit or on computation failure"},
        {"name": "ext_bridge_edge_fraction", "family": "bridge_structure", "meaning": "bridge count divided by undirected edge count; missing when exact bridge metric unavailable"},
        {"name": "ext_bridge_metrics_available", "family": "quality_flag", "meaning": "1 only when exact bridge metrics were computed"},
        {"name": "ext_exact_structure_metrics_available", "family": "quality_flag", "meaning": "1 when exact core/triangle metrics were eligible and completed, otherwise 0"},
        {"name": "ext_node_churn_rate", "family": "temporal_structure", "meaning": "node-set symmetric difference divided by the union across adjacent windows"},
        {"name": "ext_edge_churn_rate", "family": "temporal_structure", "meaning": "edge-set symmetric difference divided by the union across adjacent windows"},
        {"name": "ext_node_persistence_rate", "family": "temporal_structure", "meaning": "node intersection divided by node union across adjacent windows"},
        {"name": "ext_edge_persistence_rate", "family": "temporal_structure", "meaning": "edge intersection divided by edge union across adjacent windows"},
        {"name": "ext_temporal_two_edge_motif_count", "family": "temporal_motif", "meaning": "pairs of previous/current window edges sharing an endpoint, excluding the same persistent edge"},
        {"name": "ext_community_ari_previous", "family": "temporal_communities", "meaning": "adjusted Rand agreement for community labels on nodes shared by adjacent windows"},
        {"name": "ext_community_count_delta_previous", "family": "temporal_communities", "meaning": "change in the number of community labels from the prior snapshot"},
        {"name": "ext_pagerank_l1_delta_previous", "family": "temporal_centrality", "meaning": "L1 PageRank change on nodes present in adjacent snapshots"},
        {"name": "ext_density_delta_previous", "family": "temporal_structure", "meaning": "change in graph density from the preceding snapshot"},
        {"name": "ext_node_birth_count", "family": "temporal_structure", "meaning": "number of nodes appearing since the previous snapshot"},
        {"name": "ext_node_death_count", "family": "temporal_structure", "meaning": "number of nodes disappearing since the previous snapshot"},
        {"name": "ext_edge_birth_count", "family": "temporal_structure", "meaning": "number of edges appearing since the previous snapshot"},
        {"name": "ext_edge_death_count", "family": "temporal_structure", "meaning": "number of edges disappearing since the previous snapshot"},
    ]


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _percentile(values: np.ndarray, percentile: float) -> float:
    return float(np.percentile(values, percentile)) if len(values) else 0.0


def _gini(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    values = np.maximum(np.asarray(values, dtype=float), 0.0)
    total = float(values.sum())
    if total <= 0:
        return 0.0
    sorted_values = np.sort(values)
    n = len(sorted_values)
    index = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(index * sorted_values) / (n * total)) - ((n + 1) / n))


def _normalized_entropy(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    total = float(values.sum())
    if total <= 0 or len(values) <= 1:
        return 0.0
    p = values / total
    entropy = -float(np.sum(p * np.log(p)))
    return float(entropy / math.log(len(p)))

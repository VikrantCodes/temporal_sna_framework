from types import SimpleNamespace

import networkx as nx

from app.research.sna_extensions import ExtendedSNAExtractor, feature_inventory


def make_sna(window_id, graph, community_map):
    return SimpleNamespace(
        window_id=window_id,
        communities=SimpleNamespace(node_to_community=community_map),
        nodes=SimpleNamespace(
            pagerank={n: 1.0 / max(len(graph), 1) for n in graph.nodes},
            betweenness={n: 0.0 for n in graph.nodes},
        ),
        network=SimpleNamespace(density=nx.density(graph.to_undirected())),
    )


def test_extended_sna_captures_structure_and_adjacent_window_churn():
    g1 = nx.DiGraph()
    g1.add_edges_from([("a", "b"), ("b", "a"), ("b", "c"), ("c", "a")])
    g2 = nx.DiGraph()
    g2.add_edges_from([("a", "b"), ("b", "a"), ("b", "c"), ("c", "a"), ("c", "d")])
    extractor = ExtendedSNAExtractor({"enabled": True})
    r1 = extractor.compute(SimpleNamespace(window_id=0, graph=g1), make_sna(0, g1, {"a": 0, "b": 0, "c": 1}))
    r2 = extractor.compute(SimpleNamespace(window_id=1, graph=g2), make_sna(1, g2, {"a": 0, "b": 0, "c": 1, "d": 1}))
    assert r1["ext_reciprocity"] > 0
    assert r2["ext_node_birth_count"] == 1
    assert r2["ext_edge_birth_count"] == 1
    assert 0 <= r2["ext_node_churn_rate"] <= 1
    assert "ext_community_ari_previous" in r2


def test_feature_inventory_is_explicit_and_unique():
    inventory = feature_inventory()
    names = [item["name"] for item in inventory]
    assert len(names) >= 10
    assert len(names) == len(set(names))
    assert {"ext_edge_churn_rate", "ext_community_ari_previous", "ext_triangle_count"}.issubset(names)


def test_inventory_covers_all_emitted_feature_columns():
    g = nx.path_graph(4).to_directed()
    extractor = ExtendedSNAExtractor({"enabled": True})
    row = extractor.compute(
        SimpleNamespace(window_id=0, graph=g),
        make_sna(0, g, {0: 0, 1: 0, 2: 1, 3: 1}),
    )
    registered = {item["name"] for item in feature_inventory()}
    emitted = set(row) - {"window_id", "ext_sna_version"}
    assert emitted == registered


def test_exact_motif_metrics_are_flagged_when_graph_exceeds_size_limit():
    graph = nx.path_graph(8).to_directed()
    extractor = ExtendedSNAExtractor({"enabled": True, "max_exact_nodes": 5})
    row = extractor.compute(
        SimpleNamespace(window_id=0, graph=graph),
        make_sna(0, graph, {n: n % 2 for n in graph.nodes}),
    )
    assert row["ext_exact_structure_metrics_available"] == 0
    assert row["ext_k_core_max"] is None
    assert row["ext_triangle_count"] is None

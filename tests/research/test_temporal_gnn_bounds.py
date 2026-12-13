from __future__ import annotations

import numpy as np
import pytest


def test_dense_temporal_gnn_graph_tensors_obey_node_and_edge_caps():
    nx = pytest.importorskip("networkx")
    pytest.importorskip("torch")
    from app.models.gnn.temporal_gnn import _graph_to_tensors

    graph = nx.DiGraph()
    graph.add_nodes_from(range(60))
    for node in range(1, 60):
        graph.add_edge(0, node, weight=1.0)
    for node in range(1, 50):
        graph.add_edge(node, node + 1, weight=0.5)

    features, adjacency = _graph_to_tensors(graph, max_nodes=10, max_edges=5)
    assert tuple(features.shape) == (10, 3)
    assert tuple(adjacency.shape) == (10, 10)
    assert bool(adjacency.isfinite().all())
    # Self-loops always exist; at most five original edges can be retained.
    assert int((adjacency > 0).sum()) <= 10 + 2 * 5


def test_dense_temporal_gnn_rejects_nonpositive_graph_caps():
    nx = pytest.importorskip("networkx")
    pytest.importorskip("torch")
    from app.models.gnn.temporal_gnn import _graph_to_tensors

    graph = nx.DiGraph()
    graph.add_edge("a", "b")
    with pytest.raises(ValueError, match="max_nodes"):
        _graph_to_tensors(graph, max_nodes=0)
    with pytest.raises(ValueError, match="max_edges"):
        _graph_to_tensors(graph, max_edges=-1)


def test_dense_temporal_gnn_fits_and_scores_with_configured_caps():
    nx = pytest.importorskip("networkx")
    pytest.importorskip("torch")
    from app.models.registry import get_model

    snapshots = []
    for t in range(13):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(20))
        for node in range(1, 20):
            graph.add_edge(0, node, weight=1.0 + 0.01 * t)
        if t >= 9:
            graph.add_edge(1, 2, weight=4.0)
        snapshots.append(graph)

    model = get_model("gnn.temporal_gnn", {
        "seq_len": 4, "hidden_dim": 8, "latent_dim": 4,
        "epochs": 1, "device": "cpu", "random_state": 8,
        "max_nodes": 8, "max_edges": 6,
    })
    model.fit(snapshots[:10])
    scores = model.score_samples(snapshots)
    assert scores.shape == (len(snapshots),)
    assert np.isnan(scores[:3]).all()
    assert np.isfinite(scores[3:]).all()
    metadata = model.metadata()
    assert metadata["max_nodes"] == 8
    assert metadata["max_edges"] == 6
    assert metadata["bounded_graph_view"] is True

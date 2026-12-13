from __future__ import annotations
import numpy as np
import pytest

from app.models.registry import get_model, list_models


def test_registry_exposes_multiple_additional_model_architectures():
    names = {item["name"] for item in list_models()}
    assert {
        "ml.local_outlier_factor",
        "dl.gru_autoencoder",
        "dl.tcn_autoencoder",
        "dl.transformer_autoencoder",
        "gnn.sparse_attention_temporal",
        "dl.lstm_autoencoder",
        "gnn.temporal_gnn",
    }.issubset(names)


def test_local_outlier_factor_contract():
    x = np.random.default_rng(10).normal(size=(40, 5))
    model = get_model("ml.local_outlier_factor", {"n_neighbors": 8})
    model.fit(x[:30])
    scores = model.score_samples(x)
    assert scores.shape == (40,)
    assert np.isfinite(scores).all()
    assert model.metadata()["score_direction"] == "higher_is_more_anomalous"


@pytest.mark.parametrize("name", [
    "dl.gru_autoencoder",
    "dl.tcn_autoencoder",
    "dl.transformer_autoencoder",
])
def test_sequence_autoencoder_contract(name):
    pytest.importorskip("torch")
    rng = np.random.default_rng(21)
    train = rng.normal(size=(24, 5)).astype(np.float32)
    evaluate = np.vstack([train[:12], rng.normal(0, 1.3, size=(8, 5))]).astype(np.float32)
    model = get_model(name, {
        "seq_len": 4, "hidden_dim": 16, "latent_dim": 8,
        "epochs": 1, "batch_size": 8, "device": "cpu", "random_state": 19,
    })
    model.fit(train)
    scores = model.score_samples(evaluate)
    assert scores.shape == (len(evaluate),)
    assert np.isnan(scores[:3]).all()
    assert np.isfinite(scores[3:]).all()
    assert model.metadata()["score_calibration"] == "training_only_median_mad"


def test_sparse_attention_temporal_gnn_contract():
    nx = pytest.importorskip("networkx")
    pytest.importorskip("torch")
    snapshots = []
    for t in range(13):
        graph = nx.DiGraph()
        for node in range(10):
            graph.add_node(node)
        for node in range(9):
            graph.add_edge(node, node + 1, weight=1.0 + 0.01 * t)
        if t >= 9:
            graph.add_edge(0, 9, weight=10.0)
        snapshots.append(graph)
    model = get_model("gnn.sparse_attention_temporal", {
        "seq_len": 4, "hidden_dim": 8, "latent_dim": 4,
        "epochs": 1, "batch_size": 4, "device": "cpu",
        "max_nodes": 12, "max_edges": 40, "random_state": 3,
    })
    model.fit(snapshots[:10])
    scores = model.score_samples(snapshots)
    assert scores.shape == (len(snapshots),)
    assert np.isnan(scores[:3]).all()
    assert np.isfinite(scores[3:]).all()
    assert model.metadata()["message_passing"] == "sparse_learned_edge_attention"

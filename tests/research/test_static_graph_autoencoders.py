import networkx as nx
import numpy as np
import pytest


def _graphs():
    graphs = []
    for i in range(10):
        g = nx.DiGraph()
        g.add_edges_from([(f"n{j}", f"n{j+1}") for j in range(5 + i % 3)])
        if i in {7, 9}:
            g.add_edges_from([(f"x{k}", f"x{k+1}") for k in range(6)])
        graphs.append(g)
    return graphs


@pytest.mark.parametrize("class_name", ["GCNAutoencoderModel", "GraphSAGEAutoencoderModel"])
def test_static_gnn_models_fit_and_score_bounded_snapshots(class_name):
    torch = pytest.importorskip("torch")
    from app.models.gnn.static_graph_autoencoders import GCNAutoencoderModel, GraphSAGEAutoencoderModel
    cls = {"GCNAutoencoderModel": GCNAutoencoderModel, "GraphSAGEAutoencoderModel": GraphSAGEAutoencoderModel}[class_name]
    model = cls({"epochs": 1, "hidden_dim": 8, "latent_dim": 4, "max_nodes": 16, "max_edges": 100, "max_train_snapshots": 8, "device": "cpu"})
    model.fit(_graphs()[:8])
    scores = model.score_samples(_graphs())
    assert scores.shape == (10,)
    assert np.isfinite(scores).all()
    assert model.metadata()["score_direction"] == "higher_is_more_anomalous"


def test_added_models_registered():
    from app.models.registry import list_models
    names = {row["name"] for row in list_models()}
    assert "gnn.gcn_autoencoder" in names
    assert "gnn.graphsage_autoencoder" in names

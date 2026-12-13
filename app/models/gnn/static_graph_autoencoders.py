"""Bounded static GCN and GraphSAGE graph-snapshot autoencoders.

The models operate directly on each graph snapshot and reconstruct deterministic
node structural features from message-passed representations. They do not require
PyG, never densify a full adjacency matrix, cap per-snapshot nodes/edges, calibrate
scores from fit data only, and expose scores where higher means more anomalous.
They are static-graph baselines per temporal window, complementary to the existing
TemporalGNN and sparse temporal attention model.
"""
from __future__ import annotations

from typing import Any
import numpy as np
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register


def _graph(snapshot):
    # NetworkX Graph itself has a `.graph` metadata dict, so prefer a graph-like
    # object first and only unwrap `.graph` for wrapper/snapshot objects.
    if hasattr(snapshot, "nodes") and hasattr(snapshot, "edges"):
        return snapshot
    graph = getattr(snapshot, "graph", None)
    if graph is None or not hasattr(graph, "nodes") or not hasattr(graph, "edges"):
        raise TypeError("GNN input items must be graph-like objects or graph snapshots")
    return graph


def _snapshot_arrays(snapshot, max_nodes: int, max_edges: int):
    G = _graph(snapshot)
    all_nodes = list(G.nodes())
    if not all_nodes:
        return np.zeros((1, 4), dtype=np.float32), np.zeros((2, 0), dtype=np.int64)
    # Deterministic degree-ranked induced subgraph; no random sampling and bounded memory.
    degree_rows = []
    for node in all_nodes:
        try:
            indeg = float(G.in_degree(node)) if getattr(G, "is_directed", lambda: False)() else float(G.degree(node))
            outdeg = float(G.out_degree(node)) if getattr(G, "is_directed", lambda: False)() else float(G.degree(node))
            weighted = float(G.degree(node, weight="weight"))
        except Exception:
            indeg = outdeg = weighted = float(G.degree(node))
        degree_rows.append((node, indeg, outdeg, weighted))
    degree_rows.sort(key=lambda r: (-(r[1] + r[2]), repr(r[0])))
    nodes = [r[0] for r in degree_rows[:max_nodes]]
    index = {node: i for i, node in enumerate(nodes)}
    rows = [r for r in degree_rows[:max_nodes]]
    maxima = [max((r[j] for r in rows), default=1.0) for j in (1, 2, 3)]
    maxima = [m if np.isfinite(m) and m > 0 else 1.0 for m in maxima]
    X = np.asarray([
        [r[1] / maxima[0], r[2] / maxima[1], (r[1] + r[2]) / max(maxima[0] + maxima[1], 1.0), r[3] / maxima[2]]
        for r in rows
    ], dtype=np.float32)
    directed = bool(getattr(G, "is_directed", lambda: False)())
    edge_rows = []
    for u, v, data in G.edges(data=True):
        if u not in index or v not in index or u == v:
            continue
        weight = float(data.get("weight", 1.0))
        edge_rows.append((index[u], index[v], weight))
        if not directed:
            edge_rows.append((index[v], index[u], weight))
    edge_rows.sort(key=lambda e: (e[0], e[1]))
    if len(edge_rows) > max_edges:
        # Deterministic cap; sorted prefix is reproducible and does not allocate a dense matrix.
        edge_rows = edge_rows[:max_edges]
    if not edge_rows:
        edge_index = np.zeros((2, 0), dtype=np.int64)
    else:
        edge_index = np.asarray([[e[0] for e in edge_rows], [e[1] for e in edge_rows]], dtype=np.int64)
    return X, edge_index


class _StaticGraphAutoencoder(ResearchModel):
    family = "gnn"
    architecture = "gcn"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        try:
            import torch
            import torch.nn as nn
        except Exception as exc:
            raise ImportError(f"PyTorch is required for {self.name}") from exc
        self.torch, self.nn = torch, nn
        self.hidden_dim = int(self.config.get("hidden_dim", 16))
        self.latent_dim = int(self.config.get("latent_dim", 8))
        self.epochs = int(self.config.get("epochs", 5))
        self.learning_rate = float(self.config.get("learning_rate", 0.001))
        self.max_nodes = int(self.config.get("max_nodes", 64))
        self.max_edges = int(self.config.get("max_edges", 1024))
        self.max_train_snapshots = int(self.config.get("max_train_snapshots", 128))
        self.random_state = int(self.config.get("random_state", 42))
        # CPU is the deterministic default for these small scatter/aggregation models.
        self.device_requested = str(self.config.get("device", "cpu"))
        if min(self.hidden_dim, self.latent_dim, self.epochs, self.max_nodes, self.max_edges, self.max_train_snapshots) < 1:
            raise ValueError("GNN dimensions, epochs, node/edge caps and sample cap must be positive")
        self.device = self.torch.device("cpu")
        if self.device_requested not in {"cpu", "auto"}:
            from app.execution.environment import ExecutionEnvironment
            resolved = ExecutionEnvironment().resolve_torch_device(self.device_requested)
            # Avoid nondeterministic MPS index_add in the default experiment.
            self.device = self.torch.device("cpu" if resolved == "mps" else resolved)
        self.model = None
        self.fit_scores_ = np.asarray([], dtype=float)
        self.score_median_ = 0.0
        self.score_mad_ = 1.0
        self.actual_train_snapshots_ = 0

    def _build(self):
        torch, nn = self.torch, self.nn
        arch, hidden, latent = self.architecture, self.hidden_dim, self.latent_dim
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                mult = 1 if arch == "gcn" else 2
                self.enc1 = nn.Linear(4 * mult, hidden)
                self.enc2 = nn.Linear(hidden * mult, latent)
                self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, 4))
            @staticmethod
            def aggregate(values, edge_index):
                agg = torch.zeros_like(values)
                count = torch.zeros((values.shape[0], 1), device=values.device, dtype=values.dtype)
                if edge_index.numel():
                    src, dst = edge_index[0], edge_index[1]
                    agg.index_add_(0, dst, values[src])
                    count.index_add_(0, dst, torch.ones((len(dst), 1), device=values.device, dtype=values.dtype))
                agg = agg / torch.clamp(count, min=1.0)
                return agg
            def forward(self, X, edge_index):
                nb = self.aggregate(X, edge_index)
                if arch == "gcn":
                    h = torch.relu(self.enc1((X + nb) * 0.5))
                    nb_h = self.aggregate(h, edge_index)
                    z = torch.relu(self.enc2((h + nb_h) * 0.5))
                else:
                    h = torch.relu(self.enc1(torch.cat([X, nb], dim=1)))
                    nb_h = self.aggregate(h, edge_index)
                    z = torch.relu(self.enc2(torch.cat([h, nb_h], dim=1)))
                return self.dec(z)
        return Net().to(self.device)

    def _tensors(self, snapshot):
        X, edges = _snapshot_arrays(snapshot, self.max_nodes, self.max_edges)
        return (
            self.torch.tensor(X, dtype=self.torch.float32, device=self.device),
            self.torch.tensor(edges, dtype=self.torch.long, device=self.device),
        )

    def _errors(self, snapshots):
        vals = []
        self.model.eval()
        with self.torch.no_grad():
            for snapshot in snapshots:
                X, edges = self._tensors(snapshot)
                recon = self.model(X, edges)
                vals.append(float(((recon - X) ** 2).mean().detach().cpu()))
        return np.asarray(vals, dtype=float)

    def fit(self, X, y=None, **kwargs):
        snapshots = list(X)
        if len(snapshots) < 5:
            raise ValueError(f"{self.name} needs at least 5 graph snapshots")
        self.torch.manual_seed(self.random_state)
        try:
            self.torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        if len(snapshots) > self.max_train_snapshots:
            selected = np.linspace(0, len(snapshots) - 1, self.max_train_snapshots, dtype=int)
            snapshots = [snapshots[i] for i in selected]
        tensor_items = [self._tensors(s) for s in snapshots]
        self.model = self._build()
        optimizer = self.torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.model.train()
        for _ in range(self.epochs):
            losses = []
            for X_tensor, edge_tensor in tensor_items:
                optimizer.zero_grad(set_to_none=True)
                recon = self.model(X_tensor, edge_tensor)
                loss = ((recon - X_tensor) ** 2).mean()
                if not self.torch.isfinite(loss):
                    continue
                loss.backward()
                self.torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            if not losses:
                raise RuntimeError(f"{self.name} produced no finite training loss")
        self.fit_scores_ = self._errors(snapshots)
        self.score_median_ = float(np.median(self.fit_scores_))
        mad = float(np.median(np.abs(self.fit_scores_ - self.score_median_)) * 1.4826)
        self.score_mad_ = mad if np.isfinite(mad) and mad > 1e-8 else 1e-8
        self.actual_train_snapshots_ = len(snapshots)
        return self

    def score_samples(self, X, **kwargs):
        if self.model is None:
            raise RuntimeError("fit must be called before score_samples")
        errors = self._errors(list(X))
        normalized = (errors - self.score_median_) / self.score_mad_
        return 1.0 / (1.0 + np.exp(-np.clip(normalized, -20, 20)))

    def metadata(self):
        return {
            **super().metadata(), "architecture": self.architecture,
            "hidden_dim": self.hidden_dim, "latent_dim": self.latent_dim,
            "epochs": self.epochs, "max_nodes": self.max_nodes,
            "max_edges": self.max_edges, "actual_train_snapshots": self.actual_train_snapshots_,
            "score_calibration": "training_snapshot_median_mad", "device": str(self.device),
            "method": "bounded per-window structural-feature message-passing autoencoder",
        }


class GCNAutoencoderModel(_StaticGraphAutoencoder):
    name = "gnn.gcn_autoencoder"
    architecture = "gcn"


class GraphSAGEAutoencoderModel(_StaticGraphAutoencoder):
    name = "gnn.graphsage_autoencoder"
    architecture = "graphsage"


register(ModelSpec(GCNAutoencoderModel.name, GCNAutoencoderModel.family, GCNAutoencoderModel, backends=("cpu", "cuda", "mps", "xpu")))
register(ModelSpec(GraphSAGEAutoencoderModel.name, GraphSAGEAutoencoderModel.family, GraphSAGEAutoencoderModel, backends=("cpu", "cuda", "mps", "xpu")))

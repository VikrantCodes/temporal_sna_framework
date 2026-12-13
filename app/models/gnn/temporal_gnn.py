"""Dependency-light temporal graph autoencoder.

This implementation intentionally does not require torch-geometric. It uses a
GCN-style message passing layer implemented with dense/sparse matrix operations,
mean-pools each graph snapshot, and models the sequence of graph embeddings with
an LSTM autoencoder. This makes the first GNN research stage runnable on more
platforms while preserving a clear upgrade path to torch-geometric.
"""
from __future__ import annotations

import numpy as np
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register


def _graph_to_tensors(graph_snapshot, *, max_nodes: int | None = None, max_edges: int | None = None):
    """Build GCN tensors, optionally bounding the dense adjacency footprint.

    ``max_nodes=None`` and ``max_edges=None`` preserve legacy uncapped behavior.
    When caps are set, nodes are selected by descending total degree with a
    stringified-node tie-break for reproducibility; only edges whose endpoints
    survive the node cap are considered and at most ``max_edges`` are retained.
    The normalized adjacency remains dense, so callers comparing large graphs
    should use an explicit node cap.
    """
    import torch

    if max_nodes is not None and int(max_nodes) < 1:
        raise ValueError("max_nodes must be positive when configured")
    if max_edges is not None and int(max_edges) < 1:
        raise ValueError("max_edges must be positive when configured")

    candidate = getattr(graph_snapshot, "graph", None)
    G = candidate if hasattr(candidate, "number_of_nodes") else graph_snapshot
    if G is None or not hasattr(G, "number_of_nodes") or G.number_of_nodes() == 0:
        return torch.zeros((1, 3)), torch.eye(1)

    degree = dict(G.degree())
    if max_nodes is None or G.number_of_nodes() <= int(max_nodes):
        nodes = list(G.nodes())
    else:
        nodes = sorted(G.nodes(), key=lambda node: (-float(degree.get(node, 0)), str(node)))[:int(max_nodes)]
    idx = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    X = np.zeros((n, 3), dtype=np.float32)
    for node, i in idx.items():
        X[i, 0] = float(degree.get(node, 0))
        X[i, 1] = 1.0
        try:
            X[i, 2] = float(G.in_degree(node))
        except Exception:
            X[i, 2] = 0.0

    A = np.zeros((n, n), dtype=np.float32)
    retained_edges = 0
    for u, v, data in G.edges(data=True):
        if u not in idx or v not in idx:
            continue
        if max_edges is not None and retained_edges >= int(max_edges):
            break
        weight = float(data.get("weight", 1.0))
        A[idx[u], idx[v]] = weight
        if not G.is_directed() and u != v:
            A[idx[v], idx[u]] = weight
        retained_edges += 1

    A += np.eye(n, dtype=np.float32)
    degree_sum = A.sum(axis=1)
    degree_sum[degree_sum <= 0] = 1.0
    D = np.diag(1.0 / np.sqrt(degree_sum))
    A_norm = D @ A @ D
    return torch.tensor(X), torch.tensor(A_norm)


class TemporalGNNModel(ResearchModel):
    name = "gnn.temporal_gnn"
    family = "gnn"

    def __init__(self, config=None):
        self.config = config or {}
        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
        except Exception as exc:
            raise ImportError("PyTorch is required for gnn.temporal_gnn") from exc
        self.torch = torch
        self.nn = nn
        self.hidden_dim = int(self.config.get("hidden_dim", 32))
        self.latent_dim = int(self.config.get("latent_dim", 16))
        self.seq_len = int(self.config.get("seq_len", 6))
        self.max_nodes = self.config.get("max_nodes", None)
        self.max_edges = self.config.get("max_edges", None)
        if self.max_nodes is not None:
            self.max_nodes = int(self.max_nodes)
            if self.max_nodes < 1:
                raise ValueError("max_nodes must be positive when configured")
        if self.max_edges is not None:
            self.max_edges = int(self.max_edges)
            if self.max_edges < 1:
                raise ValueError("max_edges must be positive when configured")
        self.epochs = int(self.config.get("epochs", 15))
        self.learning_rate = float(self.config.get("learning_rate", 1e-3))
        self.device_requested = str(self.config.get("device", "auto"))
        self.model = None
        self._fitted = False
        self._input_dim = 3
        self.score_median = None
        self.score_mad = None

    def _device(self):
        from app.execution.environment import ExecutionEnvironment
        d = ExecutionEnvironment().resolve_torch_device(self.device_requested)
        if d in {"cpu", "cuda", "mps", "xpu", "npu"}:
            return self.torch.device(d)
        if d == "tpu":
            try:
                import torch_xla.core.xla_model as xm  # type: ignore
                return xm.xla_device()
            except Exception as exc:
                raise RuntimeError("TPU backend detected but torch_xla is not usable") from exc
        return self.torch.device("cpu")

    def _embed_snapshots(self, snapshots):
        t = self.torch
        embeddings = []
        with t.no_grad():
            device = next(self.model.parameters()).device if self.model is not None else t.device("cpu")
            for snap in snapshots:
                X, A = _graph_to_tensors(snap, max_nodes=self.max_nodes, max_edges=self.max_edges)
                X, A = X.to(device), A.to(device)
                h = A @ X
                if self.model is not None:
                    h = self.model.gcn1(h)
                    h = t.relu(h)
                    h = self.model.gcn2(A @ h)
                    h = t.relu(h)
                embeddings.append(h.mean(dim=0))
        return t.stack(embeddings) if embeddings else t.zeros((0, 3), device=device)

    def fit(self, X, y=None, **kwargs):
        snapshots = list(X)
        if len(snapshots) < self.seq_len + 1:
            raise ValueError(f"Need at least {self.seq_len + 1} graph snapshots")
        t, nn = self.torch, self.nn
        device = self._device()

        class Net(nn.Module):
            def __init__(self, inp, hid, latent):
                super().__init__()
                self.gcn1 = nn.Linear(inp, hid)
                self.gcn2 = nn.Linear(hid, latent)
                self.temporal = nn.GRU(latent, latent, batch_first=True)
                self.reconstruct = nn.Linear(latent, latent)

            def forward(self, seq):
                out, _ = self.temporal(seq)
                return self.reconstruct(out), out

        self.model = Net(3, self.hidden_dim, self.latent_dim).to(device)
        opt = t.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()
        self.model.train()
        for _ in range(self.epochs):
            # Rebuild embeddings each epoch so the GCN parameters remain in the
            # current autograd graph rather than reusing freed tensors.
            seq_embeds = []
            for snap in snapshots:
                Xn, A = _graph_to_tensors(snap, max_nodes=self.max_nodes, max_edges=self.max_edges)
                Xn, A = Xn.to(device), A.to(device)
                h = t.relu(self.model.gcn1(A @ Xn))
                h = t.relu(self.model.gcn2(A @ h))
                seq_embeds.append(h.mean(dim=0))
            E = t.stack(seq_embeds)
            seqs = t.stack([E[i - self.seq_len + 1:i + 1] for i in range(self.seq_len - 1, len(E))])
            opt.zero_grad(set_to_none=True)
            recon, _ = self.model(seqs)
            loss = loss_fn(recon, seqs)
            loss.backward()
            if str(device).startswith("xla"):
                try:
                    import torch_xla.core.xla_model as xm  # type: ignore
                    xm.optimizer_step(opt, barrier=True)
                except Exception:
                    opt.step()
            else:
                opt.step()

        # Calibrate score normalization from TRAINING snapshots only.
        train_err, _ = self._reconstruction_errors(snapshots)
        if len(train_err) == 0:
            raise ValueError("No training reconstruction errors available for calibration")
        self.score_median = float(np.nanmedian(train_err))
        self.score_mad = float(np.nanmedian(np.abs(train_err - self.score_median)) * 1.4826)
        if not np.isfinite(self.score_mad) or self.score_mad < 1e-8:
            self.score_mad = 1e-8
        self._fitted = True
        return self

    def _reconstruction_errors(self, snapshots):
        snapshots = list(snapshots)
        t = self.torch
        device = next(self.model.parameters()).device
        self.model.eval()
        embeddings = []
        with t.no_grad():
            for snap in snapshots:
                Xn, A = _graph_to_tensors(snap, max_nodes=self.max_nodes, max_edges=self.max_edges)
                Xn, A = Xn.to(device), A.to(device)
                h = t.relu(self.model.gcn1(A @ Xn))
                h = t.relu(self.model.gcn2(A @ h))
                embeddings.append(h.mean(dim=0))
        if len(embeddings) < self.seq_len:
            return np.empty((0,), dtype=float), np.empty((0,), dtype=int)
        E = t.stack(embeddings)
        vals = []
        ends = []
        with t.no_grad():
            for i in range(self.seq_len - 1, len(E)):
                seq = E[i - self.seq_len + 1:i + 1].unsqueeze(0)
                recon, _ = self.model(seq)
                err = float(((recon[:, -1, :] - seq[:, -1, :]) ** 2).mean().cpu())
                vals.append(err)
                ends.append(i)
        return np.asarray(vals, dtype=float), np.asarray(ends, dtype=int)

    def score_samples(self, X, **kwargs):
        if not self._fitted or self.model is None:
            raise RuntimeError("Model must be fitted before scoring")
        snapshots = list(X)
        vals, ends = self._reconstruction_errors(snapshots)
        scores = np.full(len(snapshots), np.nan, dtype=float)
        if len(vals) == 0:
            return scores
        if self.score_median is None or self.score_mad is None:
            raise RuntimeError("Model score calibration is missing")
        norm = (vals - self.score_median) / self.score_mad
        scores[ends] = 1.0 / (1.0 + np.exp(-np.clip(norm, -20, 20)))
        return scores

    def metadata(self):
        return {
            **super().metadata(),
            "seq_len": self.seq_len,
            "hidden_dim": self.hidden_dim,
            "latent_dim": self.latent_dim,
            "device": str(next(self.model.parameters()).device) if self.model is not None else None,
            "score_calibration": "training_only",
            "score_median": self.score_median,
            "score_mad": self.score_mad,
            "max_nodes": self.max_nodes,
            "max_edges": self.max_edges,
            "bounded_graph_view": self.max_nodes is not None or self.max_edges is not None,
            "node_selection": "descending_degree_then_stringified_node_id" if self.max_nodes is not None else "all_nodes",
        }


register(ModelSpec(TemporalGNNModel.name, TemporalGNNModel.family, TemporalGNNModel, backends=("cpu", "cuda", "mps", "xpu", "npu", "tpu")))

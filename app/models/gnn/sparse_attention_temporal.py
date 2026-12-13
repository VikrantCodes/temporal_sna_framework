"""Bounded sparse message-passing + temporal reconstruction graph anomaly model.

Unlike the existing dense adjacency GNN, this model caps the induced node/edge
subgraph per snapshot. It uses learned edge attention with index-add aggregation,
attention pooling, graph-global summary features, and a GRU sequence decoder.
This keeps memory bounded and avoids a mandatory torch-geometric dependency.
"""
from __future__ import annotations
import math
import logging
import numpy as np
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register

logger = logging.getLogger(__name__)

def deterministic_device_choice(requested: str, deterministic_enabled: bool, mps_fallback: str = "cpu") -> tuple[str, bool]:
    """Resolve the known MPS index_add nondeterminism when deterministic mode is active."""
    device = str(requested).lower()
    if device == "mps" and deterministic_enabled and str(mps_fallback).lower() == "cpu":
        return "cpu", True
    return device, False


def _snapshot_parts(snapshot, max_nodes: int, max_edges: int):
    candidate = getattr(snapshot, "graph", None)
    G = candidate if hasattr(candidate, "number_of_nodes") else snapshot
    if G is None or not hasattr(G, "number_of_nodes") or G.number_of_nodes() == 0:
        return (np.zeros((1, 4), np.float32), np.zeros((2, 0), np.int64),
                np.zeros((0,), np.float32), np.zeros((4,), np.float32))
    deg = dict(G.degree())
    nodes = sorted(G.nodes(), key=lambda n: (-float(deg.get(n, 0)), str(n)))[:max_nodes]
    idx = {n: i for i, n in enumerate(nodes)}
    feats = np.zeros((len(nodes), 4), dtype=np.float32)
    for node, i in idx.items():
        try:
            indeg = float(G.in_degree(node)) if G.is_directed() else float(deg.get(node, 0)) / 2.0
            outdeg = float(G.out_degree(node)) if G.is_directed() else float(deg.get(node, 0)) / 2.0
        except Exception:
            indeg = outdeg = float(deg.get(node, 0))
        try:
            weighted_in = float(G.in_degree(node, weight="weight")) if G.is_directed() else float(G.degree(node, weight="weight")) / 2.0
            weighted_out = float(G.out_degree(node, weight="weight")) if G.is_directed() else float(G.degree(node, weight="weight")) / 2.0
        except Exception:
            weighted_in, weighted_out = indeg, outdeg
        feats[i] = [np.log1p(max(0.0, indeg)), np.log1p(max(0.0, outdeg)),
                    np.log1p(max(0.0, weighted_in)), np.log1p(max(0.0, weighted_out))]
    edges_src, edges_dst, weights = [], [], []
    for u, v, data in G.edges(data=True):
        if u not in idx or v not in idx:
            continue
        edges_src.append(idx[u]); edges_dst.append(idx[v])
        weights.append(float(data.get("weight", 1.0)))
        if not G.is_directed() and u != v:
            edges_src.append(idx[v]); edges_dst.append(idx[u]); weights.append(float(data.get("weight", 1.0)))
        if len(edges_src) >= max_edges:
            break
    n, e = int(G.number_of_nodes()), int(G.number_of_edges())
    density = float(e / max(1, n * (n - 1)))
    global_feats = np.asarray([np.log1p(n), np.log1p(e), density,
                               np.log1p(float(e) / max(1, n))], dtype=np.float32)
    edge_index = np.asarray([edges_src, edges_dst], dtype=np.int64) if edges_src else np.zeros((2, 0), dtype=np.int64)
    return feats, edge_index, np.asarray(weights, dtype=np.float32), global_feats


class SparseAttentionTemporalGNN(ResearchModel):
    name = "gnn.sparse_attention_temporal"
    family = "gnn"

    def __init__(self, config=None):
        self.config = config or {}
        try:
            import torch
            import torch.nn as nn
        except Exception as exc:  # pragma: no cover
            raise ImportError("PyTorch is required for gnn.sparse_attention_temporal") from exc
        self.torch, self.nn = torch, nn
        self.seq_len = int(self.config.get("seq_len", 6))
        self.hidden_dim = int(self.config.get("hidden_dim", 32))
        self.latent_dim = int(self.config.get("latent_dim", 16))
        self.epochs = int(self.config.get("epochs", 4))
        self.learning_rate = float(self.config.get("learning_rate", 1e-3))
        self.batch_size = int(self.config.get("batch_size", 32))
        self.max_nodes = int(self.config.get("max_nodes", 64))
        self.max_edges = int(self.config.get("max_edges", 1200))
        self.random_state = int(self.config.get("random_state", 42))
        self.device_requested = str(self.config.get("device", "auto"))
        self.model = None
        self.score_median = None
        self.score_mad = None
        self._fitted = False
        self._resolved_device = None
        self._deterministic_fallback_applied = False

    def _device(self):
        from app.execution.environment import ExecutionEnvironment
        resolved = ExecutionEnvironment().resolve_torch_device(self.device_requested)
        if resolved not in {"cpu", "cuda", "mps", "xpu", "npu"}:
            resolved = "cpu"
        deterministic_enabled = bool(self.torch.are_deterministic_algorithms_enabled())
        fallback = str(self.config.get("deterministic_mps_fallback", "cpu")).lower()
        resolved, fell_back = deterministic_device_choice(resolved, deterministic_enabled, fallback)
        self._resolved_device = resolved
        self._deterministic_fallback_applied = fell_back
        if fell_back:
            logger.warning(
                "[SparseAttentionTemporalGNN] deterministic algorithms are enabled; "
                "falling back from MPS to CPU because index_add aggregation is not deterministic on MPS"
            )
        return self.torch.device(resolved)

    def _prepare(self, snapshots):
        return [_snapshot_parts(s, self.max_nodes, self.max_edges) for s in snapshots]

    def _build_network(self, device):
        t, nn = self.torch, self.nn
        hid, latent, seq_len = self.hidden_dim, self.latent_dim, self.seq_len

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.node_in = nn.Linear(4, hid)
                self.query = nn.Linear(hid, hid, bias=False)
                self.key = nn.Linear(hid, hid, bias=False)
                self.value = nn.Linear(hid, hid, bias=False)
                self.self1 = nn.Linear(hid, hid)
                self.msg1 = nn.Linear(hid, hid, bias=False)
                self.self2 = nn.Linear(hid, latent)
                self.msg2 = nn.Linear(hid, latent, bias=False)
                self.pool_attn = nn.Linear(latent, 1)
                self.global_proj = nn.Linear(4, latent)
                self.temporal = nn.GRU(latent, hid, batch_first=True)
                self.reconstruct = nn.Sequential(nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, latent))

            def _embed(self, part, device):
                xf, ei, ew, gf = part
                x = t.tensor(xf, dtype=t.float32, device=device)
                n = x.shape[0]
                h = t.relu(self.node_in(x))
                if ei.shape[1] > 0:
                    src = t.tensor(ei[0], dtype=t.long, device=device)
                    dst = t.tensor(ei[1], dtype=t.long, device=device)
                    edge_w = t.tensor(np.clip(ew, 0.0, 1e4), dtype=t.float32, device=device)
                    q, k, v = self.query(h), self.key(h), self.value(h)
                    logits = (q[src] * k[dst]).sum(dim=1) / math.sqrt(h.shape[1])
                    attn = t.sigmoid(logits).unsqueeze(1) * edge_w.unsqueeze(1)
                    aggregate = t.zeros_like(h); denom = t.zeros((n, 1), device=device)
                    aggregate.index_add_(0, dst, v[src] * attn)
                    denom.index_add_(0, dst, attn.abs())
                    aggregate = aggregate / denom.clamp_min(1.0)
                else:
                    aggregate = t.zeros_like(h)
                h1 = t.relu(self.self1(h) + self.msg1(aggregate))
                if ei.shape[1] > 0:
                    aggregate2 = t.zeros_like(h1); denom2 = t.zeros((n, 1), device=device)
                    aggregate2.index_add_(0, dst, h1[src] * attn)
                    denom2.index_add_(0, dst, attn.abs())
                    aggregate2 = aggregate2 / denom2.clamp_min(1.0)
                else:
                    aggregate2 = t.zeros_like(h1)
                h2 = t.relu(self.self2(h1) + self.msg2(aggregate2))
                alpha = t.softmax(self.pool_attn(h2).squeeze(-1), dim=0).unsqueeze(1)
                pooled = (alpha * h2).sum(dim=0)
                global_x = t.tensor(gf, dtype=t.float32, device=device)
                return pooled + self.global_proj(global_x)

            def embed_all(self, parts, device):
                return t.stack([self._embed(p, device) for p in parts])

            def forward(self, seq):
                out, _ = self.temporal(seq)
                return self.reconstruct(out)

        return Net().to(device)

    def _errors(self, parts):
        t = self.torch
        device = next(self.model.parameters()).device
        self.model.eval()
        with t.no_grad():
            embeddings = self.model.embed_all(parts, device)
            errs = np.full(len(parts), np.nan, dtype=float)
            for i in range(self.seq_len - 1, len(parts)):
                seq = embeddings[i-self.seq_len+1:i+1].unsqueeze(0)
                pred = self.model(seq)
                errs[i] = float(((pred - seq) ** 2).mean().cpu())
        return errs

    def fit(self, X, y=None, **kwargs):
        snapshots = list(X)
        if len(snapshots) < self.seq_len:
            raise ValueError(f"Need at least {self.seq_len} graph snapshots")
        self.torch.manual_seed(self.random_state)
        device = self._device()
        parts = self._prepare(snapshots)
        self.model = self._build_network(device)
        opt = self.torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        loss_fn = self.nn.MSELoss()
        n_sequences = len(parts) - self.seq_len + 1
        for _ in range(self.epochs):
            self.model.train()
            # Re-embed the exact snapshot span for each sequence minibatch.
            # This creates a fresh autograd graph per optimizer step and avoids
            # backpropagating twice through freed shared graph embeddings.
            for seq_start in range(0, n_sequences, self.batch_size):
                count = min(self.batch_size, n_sequences - seq_start)
                part_start = seq_start
                part_end = seq_start + count + self.seq_len - 1
                embeds = self.model.embed_all(parts[part_start:part_end], device)
                batch = self.torch.stack([
                    embeds[j:j+self.seq_len] for j in range(count)
                ])
                opt.zero_grad(set_to_none=True)
                prediction = self.model(batch)
                loss = loss_fn(prediction, batch)
                loss.backward()
                self.torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
        err = self._errors(parts)
        finite = err[np.isfinite(err)]
        if not len(finite):
            raise ValueError("No finite graph-sequence reconstruction errors")
        self.score_median = float(np.median(finite))
        self.score_mad = float(np.median(np.abs(finite-self.score_median)) * 1.4826)
        if not np.isfinite(self.score_mad) or self.score_mad < 1e-8:
            self.score_mad = 1e-8
        self._fitted = True
        return self

    def score_samples(self, X, **kwargs):
        if not self._fitted:
            raise RuntimeError("Model must be fitted before scoring")
        parts = self._prepare(list(X))
        err = self._errors(parts)
        scores = np.full(len(err), np.nan, dtype=float)
        finite = np.isfinite(err)
        z = (err[finite] - self.score_median) / self.score_mad
        scores[finite] = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
        return scores

    def metadata(self):
        return {**super().metadata(), "seq_len": self.seq_len, "hidden_dim": self.hidden_dim,
                "latent_dim": self.latent_dim, "epochs": self.epochs,
                "max_nodes": self.max_nodes, "max_edges": self.max_edges,
                "score_calibration": "training_only_median_mad",
                "requested_device": self.device_requested,
                "resolved_device": self._resolved_device,
                "deterministic_mps_fallback_applied": self._deterministic_fallback_applied,
                "deterministic_mps_fallback_policy": self.config.get("deterministic_mps_fallback", "cpu"),
                "message_passing": "sparse_learned_edge_attention"}


register(ModelSpec(SparseAttentionTemporalGNN.name, SparseAttentionTemporalGNN.family,
                   SparseAttentionTemporalGNN, backends=("cpu", "cuda", "mps", "xpu")))

"""Additional compact temporal autoencoders for fair research comparison.

All models share the same interface and training-only feature scaling/score
calibration. Higher score means more anomalous. Early windows without a full
sequence receive NaN and must be treated as unavailable evidence.
"""
from __future__ import annotations

import numpy as np
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register


class _SequenceAutoencoder(ResearchModel):
    family = "dl"
    architecture = "gru"

    def __init__(self, config=None):
        self.config = config or {}
        try:
            import torch
            import torch.nn as nn
        except Exception as exc:  # pragma: no cover - depends on environment
            raise ImportError(f"PyTorch is required for {self.name}") from exc
        self.torch, self.nn = torch, nn
        self.seq_len = int(self.config.get("seq_len", 8))
        self.hidden_dim = int(self.config.get("hidden_dim", 32))
        self.latent_dim = int(self.config.get("latent_dim", 16))
        self.epochs = int(self.config.get("epochs", 6))
        self.batch_size = int(self.config.get("batch_size", 64))
        self.learning_rate = float(self.config.get("learning_rate", 1e-3))
        self.random_state = int(self.config.get("random_state", 42))
        self.device_requested = str(self.config.get("device", "auto"))
        self.scaler_mean = None
        self.scaler_scale = None
        self.model = None
        self._input_dim = None
        self.score_median = None
        self.score_mad = None
        self._fitted = False

    def _resolve_device(self):
        from app.execution.environment import ExecutionEnvironment
        resolved = ExecutionEnvironment().resolve_torch_device(self.device_requested)
        if resolved in {"cpu", "cuda", "mps", "xpu", "npu"}:
            return self.torch.device(resolved)
        if resolved == "tpu":
            try:
                import torch_xla.core.xla_model as xm
                return xm.xla_device()
            except Exception as exc:  # pragma: no cover - hardware-specific
                raise RuntimeError("TPU selected but torch_xla is not usable") from exc
        return self.torch.device("cpu")

    def _build_model(self, input_dim, device):
        t, nn = self.torch, self.nn
        arch = self.architecture
        hidden, latent, seq_len = self.hidden_dim, self.latent_dim, self.seq_len

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.arch = arch
                if arch == "gru":
                    self.encoder = nn.GRU(input_dim, hidden, batch_first=True)
                    self.to_latent = nn.Linear(hidden, latent)
                    self.from_latent = nn.Linear(latent, hidden)
                    self.decoder = nn.GRU(hidden, hidden, batch_first=True)
                    self.output = nn.Linear(hidden, input_dim)
                elif arch == "tcn":
                    self.conv = nn.Sequential(
                        nn.Conv1d(input_dim, hidden, kernel_size=3, padding=1, dilation=1),
                        nn.GELU(),
                        nn.Conv1d(hidden, latent, kernel_size=3, padding=2, dilation=2),
                        nn.GELU(),
                        nn.Conv1d(latent, hidden, kernel_size=3, padding=4, dilation=4),
                        nn.GELU(),
                        nn.Conv1d(hidden, input_dim, kernel_size=1),
                    )
                elif arch == "transformer":
                    nhead = 4 if hidden % 4 == 0 else 1
                    self.input_proj = nn.Linear(input_dim, hidden)
                    self.position = nn.Parameter(t.zeros(1, seq_len, hidden))
                    layer = nn.TransformerEncoderLayer(
                        d_model=hidden, nhead=nhead, dim_feedforward=hidden * 2,
                        dropout=0.0, batch_first=True, activation="gelu",
                    )
                    self.encoder = nn.TransformerEncoder(layer, num_layers=2)
                    self.to_latent = nn.Linear(hidden, latent)
                    self.from_latent = nn.Linear(latent, hidden)
                    self.output = nn.Linear(hidden, input_dim)
                else:  # pragma: no cover - programming error
                    raise ValueError(f"Unknown architecture: {arch}")

            def forward(self, x):
                if self.arch == "gru":
                    encoded, _ = self.encoder(x)
                    z = self.to_latent(encoded[:, -1, :])
                    repeated = self.from_latent(z).unsqueeze(1).expand(-1, x.shape[1], -1)
                    decoded, _ = self.decoder(repeated)
                    return self.output(decoded)
                if self.arch == "tcn":
                    return self.conv(x.transpose(1, 2)).transpose(1, 2)
                h = self.input_proj(x) + self.position[:, :x.shape[1], :]
                h = self.encoder(h)
                return self.output(self.from_latent(self.to_latent(h)))

        return Net().to(device)

    def _make_sequences(self, X):
        if len(X) < self.seq_len:
            return np.empty((0, self.seq_len, X.shape[1]), dtype=np.float32), np.empty(0, dtype=int)
        seqs = np.stack([X[i-self.seq_len+1:i+1] for i in range(self.seq_len-1, len(X))])
        return seqs.astype(np.float32), np.arange(self.seq_len-1, len(X), dtype=int)

    def fit(self, X, y=None, **kwargs):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or len(X) < self.seq_len:
            raise ValueError(f"{self.name} requires a 2-D matrix with at least {self.seq_len} rows")
        if not np.isfinite(X).all():
            raise ValueError(f"{self.name} training matrix contains non-finite values")
        self.torch.manual_seed(self.random_state)
        if hasattr(self.torch, "use_deterministic_algorithms"):
            try:
                self.torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
        self._input_dim = X.shape[1]
        self.scaler_mean = X.mean(axis=0)
        self.scaler_scale = X.std(axis=0)
        self.scaler_scale[self.scaler_scale < 1e-8] = 1.0
        Xs = (X - self.scaler_mean) / self.scaler_scale
        seqs, _ = self._make_sequences(Xs)
        device = self._resolve_device()
        self.model = self._build_model(self._input_dim, device)
        tensor = self.torch.tensor(seqs, dtype=self.torch.float32)
        loader = self.torch.utils.data.DataLoader(
            self.torch.utils.data.TensorDataset(tensor),
            batch_size=self.batch_size, shuffle=False,
        )
        opt = self.torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        loss_fn = self.nn.MSELoss()
        for _ in range(self.epochs):
            self.model.train()
            for (batch,) in loader:
                batch = batch.to(device)
                opt.zero_grad(set_to_none=True)
                pred = self.model(batch)
                loss = loss_fn(pred, batch)
                loss.backward()
                self.torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
        err, _ = self._reconstruction_errors(X)
        finite = err[np.isfinite(err)]
        if not len(finite):
            raise ValueError(f"{self.name} produced no finite training reconstruction errors")
        self.score_median = float(np.median(finite))
        self.score_mad = float(np.median(np.abs(finite - self.score_median)) * 1.4826)
        if not np.isfinite(self.score_mad) or self.score_mad < 1e-8:
            self.score_mad = 1e-8
        self._fitted = True
        return self

    def _reconstruction_errors(self, X):
        X = np.asarray(X, dtype=np.float32)
        Xs = (X - self.scaler_mean) / self.scaler_scale
        seqs, ends = self._make_sequences(Xs)
        errors = np.full(len(X), np.nan, dtype=float)
        if not len(seqs):
            return errors, ends
        device = next(self.model.parameters()).device
        self.model.eval()
        batch_size = max(1, self.batch_size)
        vals = []
        with self.torch.no_grad():
            for start in range(0, len(seqs), batch_size):
                batch = self.torch.tensor(seqs[start:start+batch_size], dtype=self.torch.float32, device=device)
                pred = self.model(batch)
                vals.extend(((pred - batch) ** 2).mean(dim=(1, 2)).cpu().numpy().tolist())
        errors[ends] = np.asarray(vals, dtype=float)
        return errors, ends

    def score_samples(self, X, **kwargs):
        if not self._fitted:
            raise RuntimeError("Model must be fitted before scoring")
        errors, _ = self._reconstruction_errors(X)
        finite = np.isfinite(errors)
        scores = np.full(len(errors), np.nan, dtype=float)
        z = (errors[finite] - self.score_median) / self.score_mad
        scores[finite] = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
        return scores

    def metadata(self):
        device = str(next(self.model.parameters()).device) if self.model is not None else None
        return {
            **super().metadata(), "architecture": self.architecture,
            "seq_len": self.seq_len, "hidden_dim": self.hidden_dim,
            "latent_dim": self.latent_dim, "epochs": self.epochs,
            "device": device, "score_calibration": "training_only_median_mad",
            "warmup_windows": self.seq_len - 1,
        }


class GRUAutoencoderModel(_SequenceAutoencoder):
    name = "dl.gru_autoencoder"
    architecture = "gru"


class TCNAutoencoderModel(_SequenceAutoencoder):
    name = "dl.tcn_autoencoder"
    architecture = "tcn"


class TransformerAutoencoderModel(_SequenceAutoencoder):
    name = "dl.transformer_autoencoder"
    architecture = "transformer"


register(ModelSpec(GRUAutoencoderModel.name, GRUAutoencoderModel.family, GRUAutoencoderModel))
register(ModelSpec(TCNAutoencoderModel.name, TCNAutoencoderModel.family, TCNAutoencoderModel))
register(ModelSpec(TransformerAutoencoderModel.name, TransformerAutoencoderModel.family, TransformerAutoencoderModel))

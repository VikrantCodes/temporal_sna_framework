"""Portable LSTM autoencoder for temporal anomaly scoring.

Uses only PyTorch; it does not require torch-geometric and can execute on CPU,
CUDA, MPS, or compatible XPU builds. TPU/NPU support is left to their native
PyTorch backend integration and is selected only when explicitly configured.
"""
from __future__ import annotations

import numpy as np
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register


class LSTMAutoencoderModel(ResearchModel):
    name = "dl.lstm_autoencoder"
    family = "dl"

    def __init__(self, config=None):
        self.config = config or {}
        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
        except Exception as exc:
            raise ImportError("PyTorch is required for dl.lstm_autoencoder") from exc
        self.torch = torch
        self.nn = nn
        self.seq_len = int(self.config.get("seq_len", 8))
        self.hidden_dim = int(self.config.get("hidden_dim", 64))
        self.latent_dim = int(self.config.get("latent_dim", 32))
        self.epochs = int(self.config.get("epochs", 20))
        self.batch_size = int(self.config.get("batch_size", 64))
        self.learning_rate = float(self.config.get("learning_rate", 1e-3))
        self.device = str(self.config.get("device", "auto"))
        self.scaler_mean = None
        self.scaler_scale = None
        self.model = None
        self._fitted = False
        self._input_dim = None
        self.score_median = None
        self.score_mad = None

    def _resolve_device(self):
        from app.execution.environment import ExecutionEnvironment
        requested = self.device
        resolved = ExecutionEnvironment().resolve_torch_device(requested)
        if resolved in {"cpu", "cuda", "mps", "xpu", "npu"}:
            return self.torch.device(resolved)
        if resolved == "tpu":
            try:
                import torch_xla.core.xla_model as xm  # type: ignore
                return xm.xla_device()
            except Exception as exc:
                raise RuntimeError("TPU backend detected but torch_xla is not usable") from exc
        return self.torch.device("cpu")

    def _make_sequences(self, X: np.ndarray):
        if len(X) < self.seq_len:
            return np.empty((0, self.seq_len, X.shape[1]), dtype=np.float32), np.empty((0,), dtype=int)
        seqs = np.stack([X[i - self.seq_len + 1:i + 1] for i in range(self.seq_len - 1, len(X))])
        ends = np.arange(self.seq_len - 1, len(X))
        return seqs.astype(np.float32), ends

    def fit(self, X, y=None, **kwargs):
        X = np.asarray(X, dtype=np.float32)
        if len(X) < self.seq_len:
            raise ValueError(f"Need at least {self.seq_len} rows for LSTM training")
        seed = int(self.config.get("random_state", 42))
        self.torch.manual_seed(seed)
        self._input_dim = X.shape[1]
        self.scaler_mean = X.mean(axis=0)
        self.scaler_scale = X.std(axis=0)
        self.scaler_scale[self.scaler_scale < 1e-8] = 1.0
        Xs = (X - self.scaler_mean) / self.scaler_scale
        seqs, _ = self._make_sequences(Xs)
        t = self.torch
        nn = self.nn
        device = self._resolve_device()

        class Net(nn.Module):
            def __init__(self, inp, hid, latent):
                super().__init__()
                self.encoder = nn.LSTM(inp, hid, batch_first=True)
                self.to_latent = nn.Linear(hid, latent)
                self.from_latent = nn.Linear(latent, hid)
                self.decoder = nn.LSTM(hid, inp, batch_first=True)

            def forward(self, x):
                h, _ = self.encoder(x)
                z = self.to_latent(h[:, -1, :])
                repeated = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
                y, _ = self.decoder(repeated)
                return y, z

        self.model = Net(self._input_dim, self.hidden_dim, self.latent_dim).to(device)
        opt = t.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()
        tensor = t.tensor(seqs, dtype=t.float32)
        dataset = t.utils.data.TensorDataset(tensor)
        loader = t.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        self.model.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                batch = batch.to(device)
                opt.zero_grad(set_to_none=True)
                recon, _ = self.model(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                opt.step()

        # Calibrate score normalization from TRAINING windows only. Do not
        # recompute these statistics over validation/test data at scoring time.
        train_err, _ = self._reconstruction_errors(X)
        if len(train_err) == 0:
            raise ValueError("No training reconstruction errors available for calibration")
        self.score_median = float(np.nanmedian(train_err))
        self.score_mad = float(np.nanmedian(np.abs(train_err - self.score_median)) * 1.4826)
        if not np.isfinite(self.score_mad) or self.score_mad < 1e-8:
            self.score_mad = 1e-8
        self._fitted = True
        return self

    def _reconstruction_errors(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        Xs = (X - self.scaler_mean) / self.scaler_scale
        seqs, ends = self._make_sequences(Xs)
        if len(seqs) == 0:
            return np.empty((0,), dtype=float), ends
        device = next(self.model.parameters()).device
        self.model.eval()
        with self.torch.no_grad():
            inp = self.torch.tensor(seqs, dtype=self.torch.float32, device=device)
            recon, _ = self.model(inp)
            err = ((recon - inp) ** 2).mean(dim=(1, 2)).detach().cpu().numpy()
        return np.asarray(err, dtype=float), ends

    def score_samples(self, X, **kwargs):
        if not self._fitted or self.model is None:
            raise RuntimeError("Model must be fitted before scoring")
        X = np.asarray(X, dtype=np.float32)
        err, ends = self._reconstruction_errors(X)
        scores = np.full(len(X), np.nan, dtype=float)
        if len(err) == 0:
            return scores
        if self.score_median is None or self.score_mad is None:
            raise RuntimeError("Model score calibration is missing")
        # Use training-only calibration statistics for every future split.
        norm = (err - self.score_median) / self.score_mad
        scaled = 1.0 / (1.0 + np.exp(-np.clip(norm, -20, 20)))
        scores[ends] = scaled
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
        }


register(ModelSpec(LSTMAutoencoderModel.name, LSTMAutoencoderModel.family, LSTMAutoencoderModel, backends=("cpu", "cuda", "mps", "xpu", "npu", "tpu")))

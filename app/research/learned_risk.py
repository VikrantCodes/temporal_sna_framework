"""Optional supervised risk-learning experiment with independent-label guardrails.

This module refuses to create risk labels from the traditional risk score. To
run it, the caller must explicitly declare the external label source and confirm
that the target is independent of the detector/risk formula being evaluated.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


class LearnedRiskExperiment:
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", False))
        self.labels_path = self.config.get("labels_path")
        self.model = RandomForestRegressor(
            n_estimators=int(self.config.get("n_estimators", 300)),
            random_state=int(self.config.get("random_state", 42)),
            n_jobs=-1,
            min_samples_leaf=int(self.config.get("min_samples_leaf", 2)),
        )
        self.scaler = StandardScaler()

    def run(self, feature_frame: pd.DataFrame, train_idx, val_idx, test_idx) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "status": "disabled"}
        if not self.labels_path:
            return {"enabled": True, "status": "pending_data", "reason": "risk_labels_path_required"}
        contract_report: dict[str, Any] | None = None
        require_manifest = bool(self.config.get("require_independent_label_manifest", False))
        if require_manifest:
            manifest_path = self.config.get("label_manifest_path")
            if not str(manifest_path or "").strip():
                return {
                    "enabled": True, "status": "pending_data",
                    "reason": "independent_risk_label_manifest_required",
                    "model_fit_performed": False,
                }
            try:
                from app.research.independent_risk_label_contract import validate_independent_risk_label_contract
                contract_report = validate_independent_risk_label_contract(self.labels_path, manifest_path)
            except Exception as exc:
                return {
                    "enabled": True, "status": "pending_data",
                    "reason": "independent_risk_label_contract_invalid",
                    "contract_error": f"{type(exc).__name__}: {exc}",
                    "model_fit_performed": False,
                }
            if Path(contract_report["labels_path"]).resolve() != Path(self.labels_path).expanduser().resolve():
                return {"enabled": True, "status": "pending_data", "reason": "risk_label_contract_path_mismatch", "model_fit_performed": False}
            independent = True
            label_source = str(contract_report["label_source"])
        else:
            independent = bool(self.config.get("independent_labels", False))
            label_source = str(self.config.get("label_source", "")).strip()
        if not independent or not label_source:
            return {
                "enabled": True,
                "status": "pending_data",
                "reason": "independent_labels_not_declared",
                "required_config": ["independent_labels: true", "label_source: non-empty provenance description"],
                "model_fit_performed": False,
            }

        path = Path(self.labels_path)
        if not path.exists():
            raise FileNotFoundError(path)
        labels = pd.read_csv(path)
        if not {"window_id", "risk_score"}.issubset(labels.columns):
            raise ValueError("Independent risk-label file must contain window_id,risk_score")
        if labels["window_id"].isna().any() or labels["window_id"].duplicated().any():
            raise ValueError("Risk-label file must have unique, non-null window_id values")
        labels["window_id"] = pd.to_numeric(labels["window_id"], errors="coerce")
        labels["risk_score"] = pd.to_numeric(labels["risk_score"], errors="coerce")
        if labels[["window_id", "risk_score"]].isna().any().any():
            raise ValueError("Risk labels contain missing or nonnumeric window_id/risk_score values")
        if not np.isfinite(labels["window_id"].to_numpy(dtype=float)).all() or not np.isfinite(labels["risk_score"].to_numpy(dtype=float)).all():
            raise ValueError("Risk labels must be finite")
        if not np.equal(labels["window_id"].to_numpy(dtype=float) % 1.0, 0.0).all():
            raise ValueError("window_id values in risk labels must be integers")
        labels["window_id"] = labels["window_id"].astype(int)

        if "window_id" not in feature_frame.columns:
            raise ValueError("feature frame must contain window_id to align independent risk labels")
        feature_ids = pd.to_numeric(feature_frame["window_id"], errors="coerce")
        if feature_ids.isna().any() or feature_ids.duplicated().any():
            raise ValueError("feature frame must contain unique numeric window_id values")
        feature_id_to_row = {int(wid): i for i, wid in enumerate(feature_ids.to_numpy(dtype=float))}
        unknown_ids = sorted(set(labels["window_id"].tolist()) - set(feature_id_to_row))
        if unknown_ids:
            raise ValueError(f"risk-label file contains window_id values absent from features: {unknown_ids[:10]}")

        n = len(feature_frame)
        train = np.asarray(train_idx, dtype=int)
        val = np.asarray(val_idx, dtype=int)
        test = np.asarray(test_idx, dtype=int)
        _validate_splits(n, train, val, test)
        target = np.full(n, np.nan, dtype=float)
        for row in labels.itertuples(index=False):
            target[feature_id_to_row[int(row.window_id)]] = float(row.risk_score)
        if np.isfinite(target[train]).sum() < 10:
            return {"enabled": True, "status": "pending_data", "reason": "too_few_training_risk_labels"}

        exclude = {"window_id", "start_time", "end_time"}
        cols = [
            c for c in feature_frame.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(feature_frame[c])
        ]
        if not cols:
            raise ValueError("learned risk needs at least one numeric feature")
        X = feature_frame[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
        train_labeled = train[np.isfinite(target[train])]
        self.scaler.fit(X[train_labeled])
        self.model.fit(self.scaler.transform(X[train_labeled]), target[train_labeled])
        predictions = np.full(n, np.nan, dtype=float)
        predictions[:] = self.model.predict(self.scaler.transform(X))
        train_mean = float(np.mean(target[train_labeled]))

        def metrics(indices: np.ndarray) -> dict[str, Any]:
            indices = np.asarray(indices, dtype=int)
            mask = np.isfinite(target[indices])
            selected = indices[mask]
            if len(selected) == 0:
                return {"n": 0, "mae": None, "rmse": None, "r2": None, "baseline_mae": None, "baseline_rmse": None, "rmse_skill_vs_train_mean": None}
            y = target[selected]
            pred = predictions[selected]
            baseline = np.full(len(selected), train_mean, dtype=float)
            model_rmse = float(np.sqrt(mean_squared_error(y, pred)))
            baseline_rmse = float(np.sqrt(mean_squared_error(y, baseline)))
            return {
                "n": int(len(y)),
                "mae": float(mean_absolute_error(y, pred)),
                "rmse": model_rmse,
                "r2": float(r2_score(y, pred)) if len(y) > 1 else None,
                "baseline_mae": float(mean_absolute_error(y, baseline)),
                "baseline_rmse": baseline_rmse,
                "rmse_skill_vs_train_mean": float(1.0 - model_rmse / baseline_rmse) if baseline_rmse > 0 else None,
            }

        return {
            "enabled": True,
            "status": "complete",
            "target": "independent_risk_score",
            "label_source": label_source,
            "independent_labels_declared": True,
            "features": cols,
            "train_labeled_windows": int(len(train_labeled)),
            "fit_partition": "train_only",
            "validation_used_for_fit": False,
            "test_used_for_fit_or_model_selection": False,
            "independent_label_contract": contract_report,
            "train": metrics(train),
            "validation": metrics(val),
            "test": metrics(test),
        }


def _validate_splits(n_rows: int, train: np.ndarray, validation: np.ndarray, test: np.ndarray) -> None:
    for name, values in (("train", train), ("validation", validation), ("test", test)):
        if values.ndim != 1 or len(values) == 0:
            raise ValueError(f"{name} indices must be a non-empty one-dimensional array")
        if np.any(values < 0) or np.any(values >= n_rows):
            raise ValueError(f"{name} indices outside feature frame bounds")
        if len(set(values.tolist())) != len(values):
            raise ValueError(f"{name} indices contain duplicates")
    train_set, validation_set, test_set = map(set, (train.tolist(), validation.tolist(), test.tolist()))
    if train_set & validation_set or train_set & test_set or validation_set & test_set:
        raise ValueError("train, validation, and test indices must be disjoint")
    if max(train) >= min(validation) or max(validation) >= min(test):
        raise ValueError("risk-learning splits must be chronological train < validation < test")

"""Native-labelled social-account validation on a normalized MGTAB/Cresci-style export.

This is a *node/account-level* task. It must not be reported as temporally labelled
edge/window anomaly detection because the referenced social-bot bundles are generally
static snapshots and their labels describe accounts, not individual events.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Required dataset_manifest.json is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = ("dataset_name", "source_url", "license", "label_definition", "split_provenance")
    missing = [key for key in required if not str(payload.get(key, "")).strip()]
    if missing:
        raise ValueError(f"dataset_manifest.json is missing required provenance fields: {missing}")
    return payload


def _normalise_label(value: Any, manifest: dict[str, Any]) -> int | None:
    raw = str(value).strip().lower()
    positive_value = str(manifest.get("positive_label", "bot")).strip().lower()
    negative_value = str(manifest.get("negative_label", "human")).strip().lower()
    if raw == positive_value or raw in {"bot", "automated", "1"} and positive_value in {"bot", "1", "automated"}:
        return 1
    if raw == negative_value or raw in {"human", "legitimate", "0"} and negative_value in {"human", "0", "legitimate"}:
        return 0
    mapping = manifest.get("numeric_label_mapping", {})
    if isinstance(mapping, dict) and raw in {str(key).strip().lower() for key in mapping}:
        reverse = {str(key).strip().lower(): str(value).strip().lower() for key, value in mapping.items()}
        mapped = reverse[raw]
        if mapped == positive_value:
            return 1
        if mapped == negative_value:
            return 0
    return None


def _safe_auc(labels: np.ndarray, scores: np.ndarray, metric: str) -> float | None:
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores) if metric == "roc_auc" else average_precision_score(labels, scores))


def validate_social_bot_bundle(data_dir: str | Path, output_dir: str | Path, *, seed: int = 1701) -> dict[str, Any]:
    """Fit train-only ML baselines on native account labels using a supplied fixed split.

    Required files:
      * dataset_manifest.json with source/license/label/split provenance;
      * nodes.csv containing node_id,label,split and numeric node features;
      * edges.csv containing source,target (optional but recommended).

    split values must already be train, validation, or test and must come from a
    documented fixed split. The test split is not used for model selection.
    """
    data_dir = Path(data_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest(data_dir / "dataset_manifest.json")
    nodes_path = data_dir / "nodes.csv"
    edges_path = data_dir / "edges.csv"
    if not nodes_path.is_file():
        raise FileNotFoundError(
            f"Expected normalized social account table at {nodes_path}. Convert the locally obtained "
            "MGTAB/Cresci export to nodes.csv (node_id,label,split,numeric features); do not invent timestamps."
        )
    nodes = pd.read_csv(nodes_path)
    if not {"node_id", "label", "split"}.issubset(nodes.columns):
        raise ValueError("nodes.csv must contain node_id,label,split and one or more numeric feature columns")
    if nodes["node_id"].isna().any() or nodes["node_id"].astype(str).duplicated().any():
        raise ValueError("nodes.csv node_id must be unique and non-null")
    nodes["split"] = nodes["split"].astype(str).str.lower().str.strip()
    if not set(nodes["split"].unique()).issubset({"train", "validation", "val", "test"}):
        raise ValueError("nodes.csv split values must be train, validation/val, or test")
    nodes.loc[nodes["split"] == "val", "split"] = "validation"
    if any((nodes["split"] == split).sum() == 0 for split in ("train", "validation", "test")):
        raise ValueError("The fixed native-label split must contain non-empty train, validation and test partitions")

    labels = np.asarray([_normalise_label(v, manifest) for v in nodes["label"]], dtype=object)
    known = np.asarray([value is not None for value in labels], dtype=bool)
    y = np.asarray([-1 if value is None else int(value) for value in labels], dtype=int)
    numeric_columns = [
        col for col in nodes.columns
        if col not in {"node_id", "label", "split", "timestamp", "created_at"}
        and pd.api.types.is_numeric_dtype(nodes[col])
    ]
    if not numeric_columns:
        raise ValueError("No numeric feature columns found in nodes.csv")
    feature = nodes[numeric_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)

    edge_stats = {"present": False, "edges": 0, "unmatched_endpoints": 0}
    if edges_path.is_file():
        edges = pd.read_csv(edges_path)
        if not {"source", "target"}.issubset(edges.columns):
            raise ValueError("edges.csv must contain source,target columns")
        ids = nodes["node_id"].astype(str)
        position = {node_id: index for index, node_id in enumerate(ids)}
        src = edges["source"].astype(str).map(position)
        dst = edges["target"].astype(str).map(position)
        valid = src.notna() & dst.notna()
        in_degree = np.zeros(len(nodes), dtype=float)
        out_degree = np.zeros(len(nodes), dtype=float)
        np.add.at(out_degree, src[valid].astype(int).to_numpy(), 1.0)
        np.add.at(in_degree, dst[valid].astype(int).to_numpy(), 1.0)
        feature = np.column_stack([feature, np.log1p(in_degree), np.log1p(out_degree)])
        numeric_columns += ["static_log1p_in_degree", "static_log1p_out_degree"]
        edge_stats = {"present": True, "edges": int(len(edges)), "unmatched_endpoints": int((~valid).sum())}

    train_all = np.flatnonzero(nodes["split"].to_numpy() == "train")
    val_all = np.flatnonzero(nodes["split"].to_numpy() == "validation")
    test_all = np.flatnonzero(nodes["split"].to_numpy() == "test")
    train = train_all[known[train_all]]
    validation = val_all[known[val_all]]
    test = test_all[known[test_all]]
    if len(train) < 10 or len(validation) < 2 or len(test) < 2:
        raise ValueError("Too few labelled nodes in train/validation/test after excluding unknown labels")
    if len(np.unique(y[train])) < 2 or len(np.unique(y[validation])) < 2:
        raise ValueError("Training and validation splits must each contain both bot and human labels")

    scaler = StandardScaler().fit(feature[train])
    X = scaler.transform(feature)
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=int(seed)),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=int(seed), n_jobs=-1,
        ),
    }
    reports: dict[str, Any] = {}
    prediction_rows = []
    for name, model in models.items():
        model.fit(X[train], y[train])
        classes = list(model.classes_)
        positive_col = classes.index(1)
        val_scores = model.predict_proba(X[validation])[:, positive_col]
        thresholds = np.unique(np.concatenate(([0.0], val_scores, [1.0])))
        candidates = []
        for threshold in thresholds:
            pred = (val_scores >= threshold).astype(int)
            candidates.append((f1_score(y[validation], pred, zero_division=0), float(threshold)))
        best_f1 = max(score for score, _ in candidates)
        threshold = max(thr for score, thr in candidates if score == best_f1)
        test_scores = model.predict_proba(X[test])[:, positive_col]
        test_pred = (test_scores >= threshold).astype(int)
        reports[name] = {
            "threshold": threshold,
            "threshold_selection_partition": "validation_only",
            "test_used_for_threshold_selection": False,
            "test": {
                "n": int(len(test)),
                "positives": int(y[test].sum()),
                "negatives": int((y[test] == 0).sum()),
                "roc_auc": _safe_auc(y[test], test_scores, "roc_auc"),
                "average_precision": _safe_auc(y[test], test_scores, "average_precision"),
                "precision": float(precision_score(y[test], test_pred, zero_division=0)),
                "recall": float(recall_score(y[test], test_pred, zero_division=0)),
                "f1": float(f1_score(y[test], test_pred, zero_division=0)),
                "predicted_positive_rate": float(test_pred.mean()),
            },
        }
        for idx, score, pred in zip(test, test_scores, test_pred):
            prediction_rows.append({"model": name, "node_id": str(nodes.iloc[int(idx)]["node_id"]), "label": int(y[idx]), "score": float(score), "prediction": int(pred), "threshold": threshold})

    pd.DataFrame(prediction_rows).to_csv(output_dir / "social_bot_test_predictions.csv", index=False)
    report = {
        "schema_version": "native_social_account_label_validation_v1",
        "status": "COMPLETE_REVIEW_REQUIRED",
        "dataset": manifest,
        "native_labels_available": True,
        "native_label_definition": str(manifest["label_definition"]),
        "target": "social_account_bot_vs_human",
        "unit_of_analysis": "account/node",
        "model_families": ["classical_ml"],
        "source_node_rows": int(len(nodes)),
        "known_label_rows": int(known.sum()),
        "unknown_label_rows_excluded_from_metrics": int((~known).sum()),
        "split_counts": {
            name: {"total": int(np.sum(nodes["split"].to_numpy() == name)), "labelled": int(np.sum((nodes["split"].to_numpy() == name) & known))}
            for name in ("train", "validation", "test")
        },
        "features": numeric_columns,
        "edge_features": edge_stats,
        "models": reports,
        "temporal_event_anomaly_labels_available": False,
        "event_time_replay_performed": False,
        "claim_boundary": (
            "This is native-label social account/bot classification on a static or snapshot graph. "
            "It does not by itself validate temporal event-window anomaly detection, harmfulness, or intervention impact. "
            "No timestamps are fabricated."
        ),
        "artifacts": {"predictions": "social_bot_test_predictions.csv"},
    }
    (output_dir / "social_bot_native_label_validation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report

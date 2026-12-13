"""Leakage-resistant cross-dataset evaluation for a frozen anomaly detector.

Input feature tables are produced by the shared RepresentationBuilder. The
source is used for fitting/calibration; the independent target is used only for
final metrics. Target labels never choose model settings or thresholds.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

_METADATA = {"window_id", "start_time", "end_time", "timestamp"}


def _numeric_features(frame: pd.DataFrame, *, table_name: str) -> tuple[np.ndarray, list[str]]:
    if "window_id" not in frame.columns:
        raise ValueError(f"{table_name} feature table must contain window_id")
    numeric_ids = pd.to_numeric(frame["window_id"], errors="coerce")
    ids_array = numeric_ids.to_numpy(dtype=float)
    if numeric_ids.isna().any() or not np.isfinite(ids_array).all():
        raise ValueError(f"{table_name} feature table window_id values must be numeric and finite")
    if not np.equal(ids_array % 1.0, 0.0).all():
        raise ValueError(f"{table_name} feature table window_id values must be integers")
    if numeric_ids.astype(int).duplicated().any():
        raise ValueError(f"{table_name} feature table must have unique window_id values after integer normalization")
    columns = [
        str(c) for c in frame.columns
        if c not in _METADATA and pd.api.types.is_numeric_dtype(frame[c])
    ]
    if not columns:
        raise ValueError(f"{table_name} feature table has no numeric feature columns")
    X = frame[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError(f"{table_name} feature table contains non-finite values after normalization")
    return X, columns


def _label_map(labels: pd.DataFrame, *, require_split: bool, table_name: str) -> dict[int, int]:
    required = {"window_id", "label"}
    if require_split:
        required.add("split")
    if not required.issubset(labels.columns):
        raise ValueError(f"{table_name} labels must contain {sorted(required)}")
    if labels["window_id"].isna().any() or labels["window_id"].duplicated().any():
        raise ValueError(f"{table_name} labels must have unique, non-null window_id")
    numeric = pd.to_numeric(labels["label"], errors="coerce")
    if numeric.isna().any() or not numeric.isin([0, 1]).all():
        raise ValueError(f"{table_name} label values must be binary 0/1")
    result: dict[int, int] = {}
    for wid, y in zip(labels["window_id"], numeric):
        numeric_id = float(wid)
        if not np.isfinite(numeric_id) or not numeric_id.is_integer():
            raise ValueError(f"{table_name} window_id values must be integers")
        result[int(numeric_id)] = int(y)
    return result


def _metrics(y_true: np.ndarray, scores: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    if len(y_true) == 0:
        raise ValueError("cannot compute metrics for an empty labeled partition")
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    negatives = int((y_true == 0).sum())
    positives = int((y_true == 1).sum())
    return {
        "n": int(len(y_true)),
        "positives": positives,
        "negatives": negatives,
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, scores)) if positives else None,
        "roc_auc": float(roc_auc_score(y_true, scores)) if positives and negatives else None,
        "false_alarm_rate": float(fp / negatives) if negatives else None,
        "false_alarm_count": int(fp),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def _choose_validation_threshold(y: np.ndarray, scores: np.ndarray, max_false_alarm_rate: float) -> tuple[float, dict[str, Any]]:
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("source validation labels must contain both clean (0) and anomaly (1) windows")
    if not 0 <= max_false_alarm_rate <= 1:
        raise ValueError("max_false_alarm_rate must be in [0, 1]")
    candidates = np.unique(np.concatenate([
        scores,
        [np.nextafter(float(np.min(scores)), -np.inf), np.nextafter(float(np.max(scores)), np.inf)],
    ]))
    rows = []
    for threshold in candidates:
        prediction = (scores >= threshold).astype(int)
        met = _metrics(y, scores, prediction)
        if met["false_alarm_rate"] is not None and met["false_alarm_rate"] <= max_false_alarm_rate + 1e-12:
            rows.append((float(met["f1"]), float(met["recall"]), float(met["precision"]), float(threshold), met))
    if not rows:
        # The all-negative policy is always feasible when the FAR cap is >= 0;
        # this guard catches numerical or validation implementation regressions.
        raise RuntimeError("no validation threshold satisfies the configured false-alarm cap")
    # Deterministic tie break: F1, recall, precision, then the higher threshold.
    rows.sort(key=lambda row: (row[0], row[1], row[2], row[3]), reverse=True)
    _, _, _, threshold, metrics = rows[0]
    return threshold, metrics


def evaluate_cross_dataset_frames(
    source_features: pd.DataFrame,
    source_labels: pd.DataFrame,
    target_features: pd.DataFrame,
    target_labels: pd.DataFrame,
    *,
    source_dataset_id: str,
    target_dataset_id: str,
    max_false_alarm_rate: float = 0.20,
    n_estimators: int = 300,
    random_state: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit Isolation Forest on source-clean train, calibrate on source validation,
    and evaluate once on a distinct labeled target dataset.
    """
    source_dataset_id = str(source_dataset_id).strip()
    target_dataset_id = str(target_dataset_id).strip()
    if not source_dataset_id or not target_dataset_id or source_dataset_id == target_dataset_id:
        raise ValueError("source_dataset_id and target_dataset_id must be non-empty and different")
    if "split" not in source_labels.columns:
        raise ValueError("source labels require split values train/validation; target is never used to calibrate")
    src_splits = source_labels["split"].astype(str).str.strip().str.lower()
    allowed = {"train", "validation", "test"}
    unknown_splits = sorted(set(src_splits) - allowed)
    if unknown_splits:
        raise ValueError(f"unknown source split values: {unknown_splits}")
    if (src_splits == "train").sum() == 0 or (src_splits == "validation").sum() == 0:
        raise ValueError("source labels must include train and validation partitions")
    source_ids = set(pd.to_numeric(source_features["window_id"], errors="raise").astype(int).tolist())
    target_ids = set(pd.to_numeric(target_features["window_id"], errors="raise").astype(int).tolist())
    source_labels_clean = source_labels.copy()
    source_labels_clean["split"] = src_splits
    source_map = _label_map(source_labels_clean, require_split=True, table_name="source")
    target_map = _label_map(target_labels, require_split=False, table_name="target")
    if not set(source_map).issubset(source_ids):
        raise ValueError("source label table references window IDs not present in source features")
    if not set(target_map).issubset(target_ids):
        raise ValueError("target label table references window IDs not present in target features")

    X_source, source_columns = _numeric_features(source_features, table_name="source")
    X_target, target_columns = _numeric_features(target_features, table_name="target")
    if source_columns != target_columns:
        raise ValueError(
            "source and target feature schemas differ; do not silently drop/reorder features: "
            f"source={source_columns}, target={target_columns}"
        )
    source_row = {int(w): i for i, w in enumerate(pd.to_numeric(source_features["window_id"], errors="raise").astype(int))}
    target_row = {int(w): i for i, w in enumerate(pd.to_numeric(target_features["window_id"], errors="raise").astype(int))}

    train_ids = [int(r.window_id) for r in source_labels_clean.itertuples() if str(r.split).lower() == "train" and int(r.label) == 0]
    validation_rows = [r for r in source_labels_clean.itertuples() if str(r.split).lower() == "validation"]
    val_ids = [int(r.window_id) for r in validation_rows]
    if len(train_ids) < 10:
        raise ValueError(f"need at least 10 labeled clean source training windows; got {len(train_ids)}")
    if not val_ids:
        raise ValueError("source validation partition is empty")
    y_val = np.asarray([source_map[w] for w in val_ids], dtype=int)
    if set(y_val.tolist()) != {0, 1}:
        raise ValueError("source validation partition must contain both clean and anomaly windows")

    model = IsolationForest(
        n_estimators=int(n_estimators),
        contamination="auto",
        random_state=int(random_state),
        n_jobs=-1,
    )
    model.fit(np.vstack([X_source[source_row[w]] for w in train_ids]))
    source_val_scores = -model.decision_function(np.vstack([X_source[source_row[w]] for w in val_ids]))
    threshold, source_val_metrics = _choose_validation_threshold(y_val, source_val_scores, max_false_alarm_rate)

    target_ids_ordered = [int(x) for x in pd.to_numeric(target_features["window_id"], errors="raise").astype(int)]
    labeled_target_ids = [w for w in target_ids_ordered if w in target_map]
    if not labeled_target_ids:
        raise ValueError("target labels do not match any target feature rows")
    X_target_labeled = np.vstack([X_target[target_row[w]] for w in labeled_target_ids])
    target_scores = -model.decision_function(X_target_labeled)
    y_target = np.asarray([target_map[w] for w in labeled_target_ids], dtype=int)
    target_pred = (target_scores >= threshold).astype(int)
    target_metrics = _metrics(y_target, target_scores, target_pred)
    row_frame = pd.DataFrame({
        "window_id": labeled_target_ids,
        "label": y_target,
        "anomaly_score": target_scores,
        "source_validation_threshold": float(threshold),
        "prediction": target_pred,
        "dataset_id": target_dataset_id,
    })
    report = {
        "status": "complete",
        "protocol": "cross_dataset_iforest_source_validation_calibration_v1",
        "model": "IsolationForest",
        "source_dataset_id": source_dataset_id,
        "target_dataset_id": target_dataset_id,
        "source_train_clean_window_count": int(len(train_ids)),
        "source_validation_window_count": int(len(val_ids)),
        "source_validation_metrics_at_selected_threshold": source_val_metrics,
        "target_evaluation_metrics": target_metrics,
        "selected_threshold": float(threshold),
        "threshold_selected_on": "source_validation_only",
        "target_labels_used_for_tuning": False,
        "feature_columns": source_columns,
        "max_false_alarm_rate_on_source_validation": float(max_false_alarm_rate),
        "frozen_detector_after_source_fit": True,
        "independent_target_ground_truth_required": True,
        "limitations": [
            "A complete run demonstrates transfer of this detector and feature contract only; it is not proof of generalization to every domain.",
            "Target labels must be independently obtained and must not be used to choose features, model parameters, or the threshold.",
            "Injected benchmark labels are not independent real-world ground truth for the target dataset.",
        ],
    }
    return report, row_frame


def run_cross_dataset_from_csvs(
    source_features_csv: str | Path,
    source_labels_csv: str | Path,
    target_features_csv: str | Path,
    target_labels_csv: str | Path,
    *,
    source_dataset_id: str,
    target_dataset_id: str,
    output_dir: str | Path,
    max_false_alarm_rate: float = 0.20,
    n_estimators: int = 300,
    random_state: int = 42,
) -> dict[str, Any]:
    source_features = pd.read_csv(source_features_csv)
    source_labels = pd.read_csv(source_labels_csv)
    target_features = pd.read_csv(target_features_csv)
    target_labels = pd.read_csv(target_labels_csv)
    report, predictions = evaluate_cross_dataset_frames(
        source_features, source_labels, target_features, target_labels,
        source_dataset_id=source_dataset_id,
        target_dataset_id=target_dataset_id,
        max_false_alarm_rate=max_false_alarm_rate,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cross_dataset_summary.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    predictions.to_csv(out / "cross_dataset_predictions.csv", index=False)
    return report

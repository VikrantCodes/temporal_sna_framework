#!/usr/bin/env python3
"""Chronological, native-label validation on the public Elliptic transaction graph.

This is a separate cross-domain graph experiment. It does not relabel CollegeMsg,
change the frozen HIGGS baseline, or treat transaction illicitness as a generic social
risk/impact label. Unknown-label transactions are excluded from supervised metrics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import shutil
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET_BASE_URL = "https://data.pyg.org/datasets/elliptic"
DATASET_FILENAMES = {
    "features": "elliptic_txs_features.csv",
    "classes": "elliptic_txs_classes.csv",
    "edges": "elliptic_txs_edgelist.csv",
}
# PyTorch Geometric downloads each official CSV from a ZIP endpoint.
DATASET_URLS = {key: f"{DATASET_BASE_URL}/{filename}.zip" for key, filename in DATASET_FILENAMES.items()}
HF_RAW_BASE_URLS = (
    "https://huggingface.co/datasets/rexaro/elliptic-bitcoin-dataset/resolve/main",
    "https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main",
)
FALLBACK_DATASET_URLS = {key: f"{HF_RAW_BASE_URLS[0]}/{filename}?download=true" for key, filename in DATASET_FILENAMES.items()}
SECONDARY_FALLBACK_DATASET_URLS = {key: f"{HF_RAW_BASE_URLS[1]}/{filename}?download=true" for key, filename in DATASET_FILENAMES.items()}
OFFICIAL_DESCRIPTION_URL = "https://www.elliptic.co/insights/elliptic-dataset-cryptocurrency-financial-crime/"
PYG_DATASET_DOCUMENTATION_URL = "https://pytorch-geometric.readthedocs.io/en/2.6.0/_modules/torch_geometric/datasets/elliptic.html"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stream_download(url: str, dest: Path, timeout: int = 180) -> None:
    """Stream downloads to disk; the feature file is too large to keep in RAM."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "TemporalSNAResearch/1.1 public academic dataset loader"})
    with urllib.request.urlopen(request, timeout=timeout) as response, dest.open("wb") as out:
        status = getattr(response, "status", 200)
        if status < 200 or status >= 300:
            raise RuntimeError(f"HTTP {status} downloading {url}")
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            out.write(block)
    if not dest.is_file() or dest.stat().st_size < 100:
        raise RuntimeError(f"Downloaded file is implausibly small: {url}")


def _validate_csv_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size < 100:
        raise RuntimeError(f"Downloaded CSV is missing or implausibly small: {path}")
    with path.open("rb") as stream:
        prefix = stream.read(4096).lstrip().lower()
    if prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html") or b"404 not found" in prefix[:1024]:
        raise RuntimeError(f"Download appears to be an HTML error page rather than CSV: {path}")


def _extract_named_csv(archive_path: Path, csv_name: str, destination: Path) -> None:
    """Extract only the expected member, avoiding zip-slip and unrelated files."""
    with zipfile.ZipFile(archive_path, "r") as archive:
        matches = [item for item in archive.infolist() if not item.is_dir() and PurePosixPath(item.filename.replace("\\", "/")).name == csv_name]
        if len(matches) != 1:
            raise RuntimeError(f"Expected exactly one {csv_name!r} member in archive; found {len(matches)}")
        member = matches[0]
        if member.file_size < 100:
            raise RuntimeError(f"Archive member {csv_name} is implausibly small")
        temporary = destination.with_suffix(destination.suffix + ".extracting")
        try:
            with archive.open(member, "r") as source, temporary.open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
            _validate_csv_file(temporary)
            temporary.replace(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise


def download_elliptic_asset(key: str, destination: Path, timeout: int = 180) -> str:
    """Download one Elliptic asset from official PyG ZIP, then two public raw mirrors."""
    if key not in DATASET_FILENAMES:
        raise ValueError(f"Unknown Elliptic asset key: {key}")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    csv_name = DATASET_FILENAMES[key]
    attempts = [
        (DATASET_URLS[key], "zip"),
        (FALLBACK_DATASET_URLS[key], "csv"),
        (SECONDARY_FALLBACK_DATASET_URLS[key], "csv"),
    ]
    errors: list[str] = []
    for index, (url, kind) in enumerate(attempts):
        temp = destination.with_suffix(destination.suffix + f".download{index}")
        try:
            _stream_download(url, temp, timeout=timeout)
            if kind == "zip" and zipfile.is_zipfile(temp):
                _extract_named_csv(temp, csv_name, destination)
            else:
                _validate_csv_file(temp)
                temp.replace(destination)
            _validate_csv_file(destination)
            return url
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            temp.unlink(missing_ok=True)
    raise RuntimeError("All public Elliptic mirrors failed: " + " | ".join(errors))


def ensure_dataset_files(data_dir: Path) -> dict[str, Path]:
    files = {key: data_dir / filename for key, filename in DATASET_FILENAMES.items()}
    errors: list[str] = []
    for key, path in files.items():
        if path.is_file():
            try:
                _validate_csv_file(path)
                continue
            except Exception as exc:
                path.unlink(missing_ok=True)
                errors.append(f"invalid cached {key}: {type(exc).__name__}: {exc}")
        try:
            download_elliptic_asset(key, path)
        except Exception as exc:
            errors.append(f"{key}: {type(exc).__name__}: {exc}")
    missing = [key for key, path in files.items() if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Could not obtain all public Elliptic CSVs. The PyG endpoint uses <filename>.csv.zip; "
            "the loader tried that plus two public Hugging Face raw-file mirrors. No paid API is required. "
            f"Missing={missing}; errors={errors}; primary_docs={PYG_DATASET_DOCUMENTATION_URL}; "
            f"dataset_info={OFFICIAL_DESCRIPTION_URL}. Download the three CSVs manually if all mirrors are unavailable."
        )
    return files


def _read_csv_no_assumed_header(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    if frame.empty:
        raise ValueError(f"Empty CSV: {path}")
    first = [str(x).strip().lower() for x in frame.iloc[0, : min(3, frame.shape[1])].tolist()]
    if any(value in {"txid", "txid1", "txid2", "class", "time_step", "timestamp", "source", "target"} for value in first):
        frame = frame.iloc[1:].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"CSV contains only a header: {path}")
    return frame


def _clean_id(value: Any) -> str:
    value = str(value).strip()
    if value.endswith(".0") and value[:-2].isdigit():
        value = value[:-2]
    return value


def load_elliptic_tables(data_dir: Path) -> dict[str, Any]:
    """Load the three native dataset files and construct time-safe historical degrees."""
    files = ensure_dataset_files(data_dir)
    features_raw = _read_csv_no_assumed_header(files["features"])
    if features_raw.shape[1] < 4:
        raise ValueError(f"Expected transaction id, time step and numeric features; got {features_raw.shape[1]} columns")
    ids = features_raw.iloc[:, 0].map(_clean_id).astype(str)
    steps = pd.to_numeric(features_raw.iloc[:, 1], errors="coerce")
    if steps.isna().any():
        raise ValueError("Elliptic feature file contains non-numeric/missing time_step values")
    steps = steps.astype(int).to_numpy()
    if ids.duplicated().any():
        raise ValueError("Elliptic transaction IDs are not unique")

    feature_values = features_raw.iloc[:, 2:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    feature_values = np.nan_to_num(feature_values, nan=0.0, posinf=0.0, neginf=0.0)
    feature_names = [f"elliptic_feature_{i:03d}" for i in range(1, feature_values.shape[1] + 1)]

    class_raw = _read_csv_no_assumed_header(files["classes"])
    if class_raw.shape[1] < 2:
        raise ValueError("Elliptic class file must have transaction id and class columns")
    class_ids = class_raw.iloc[:, 0].map(_clean_id).astype(str)
    raw_class = class_raw.iloc[:, 1].astype(str).str.strip().str.lower()
    label_lookup: dict[str, int | None] = {}
    for txid, cls in zip(class_ids, raw_class):
        if cls in {"1", "illicit"}:
            label_lookup[txid] = 1
        elif cls in {"2", "licit"}:
            label_lookup[txid] = 0
        else:
            label_lookup[txid] = None
    y = np.array([label_lookup.get(txid, None) if txid in label_lookup else None for txid in ids], dtype=object)

    # Add causal/past degree features only: an edge contributes to a node's observed
    # degree at that node's own time step only if the opposite endpoint already exists.
    edge_raw = _read_csv_no_assumed_header(files["edges"])
    if edge_raw.shape[1] < 2:
        raise ValueError("Elliptic edge file must contain two transaction-id columns")
    src = edge_raw.iloc[:, 0].map(_clean_id).astype(str)
    dst = edge_raw.iloc[:, 1].map(_clean_id).astype(str)
    position = {txid: idx for idx, txid in enumerate(ids)}
    src_idx_series = src.map(position)
    dst_idx_series = dst.map(position)
    valid = src_idx_series.notna() & dst_idx_series.notna()
    src_idx = src_idx_series[valid].astype(int).to_numpy()
    dst_idx = dst_idx_series[valid].astype(int).to_numpy()
    in_degree = np.zeros(len(ids), dtype=np.float64)
    out_degree = np.zeros(len(ids), dtype=np.float64)
    if len(src_idx):
        src_step = steps[src_idx]
        dst_step = steps[dst_idx]
        in_mask = src_step <= dst_step
        out_mask = dst_step <= src_step
        np.add.at(in_degree, dst_idx[in_mask], 1.0)
        np.add.at(out_degree, src_idx[out_mask], 1.0)
    X = np.column_stack([feature_values, np.log1p(in_degree), np.log1p(out_degree)])
    feature_names.extend(["past_log1p_in_degree", "past_log1p_out_degree"])
    labels = np.array([np.nan if value is None else float(value) for value in y], dtype=np.float64)
    return {
        "ids": np.asarray(ids, dtype=object),
        "time_steps": steps,
        "X": X,
        "feature_names": feature_names,
        "labels": labels,
        "files": files,
        "valid_edge_count": int(valid.sum()),
        "ignored_edge_count": int((~valid).sum()),
        "raw_rows": int(len(ids)),
    }


def chronological_masks(time_steps: np.ndarray, train_fraction: float = 0.60, validation_fraction: float = 0.20) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if not (0.4 <= train_fraction <= 0.8 and 0.1 <= validation_fraction <= 0.3 and train_fraction + validation_fraction < 1.0):
        raise ValueError("Require train_fraction in [0.4,0.8], validation_fraction in [0.1,0.3], and their sum < 1")
    unique_steps = np.array(sorted(np.unique(time_steps)))
    if len(unique_steps) < 5:
        raise ValueError("At least five distinct time steps are required for chronological train/validation/test")
    cut_train = max(1, min(len(unique_steps) - 2, int(math.floor(len(unique_steps) * train_fraction))))
    cut_val = max(cut_train + 1, min(len(unique_steps) - 1, int(math.floor(len(unique_steps) * (train_fraction + validation_fraction)))))
    train_steps = unique_steps[:cut_train]
    val_steps = unique_steps[cut_train:cut_val]
    test_steps = unique_steps[cut_val:]
    train = np.isin(time_steps, train_steps)
    validation = np.isin(time_steps, val_steps)
    test = np.isin(time_steps, test_steps)
    if np.any(train & validation) or np.any(train & test) or np.any(validation & test):
        raise AssertionError("Chronological split masks overlap")
    if not (train_steps.max() < val_steps.min() and val_steps.max() < test_steps.min()):
        raise AssertionError("Temporal split order violated")
    return train, validation, test, {
        "train_steps": [int(train_steps.min()), int(train_steps.max())],
        "validation_steps": [int(val_steps.min()), int(val_steps.max())],
        "test_steps": [int(test_steps.min()), int(test_steps.max())],
        "unique_time_steps": int(len(unique_steps)),
        "chronological_nonoverlap": True,
    }


def choose_threshold_on_validation(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Choose F1 threshold from validation labels only; higher threshold breaks ties."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y_true) != len(scores) or len(y_true) == 0 or len(np.unique(y_true)) < 2:
        raise ValueError("Threshold selection requires aligned validation data with both native classes")
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if not len(thresholds):
        raise ValueError("No finite threshold candidates available on validation data")
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
    best = np.flatnonzero(np.isclose(f1, np.nanmax(f1)))
    return float(thresholds[int(best[-1])])


def score_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predicted = (scores >= float(threshold)).astype(int)
    negatives = int((y_true == 0).sum())
    fp = int(((y_true == 0) & (predicted == 1)).sum())
    positives = int((y_true == 1).sum())
    tp = int(((y_true == 1) & (predicted == 1)).sum())
    both_classes = len(np.unique(y_true)) == 2
    return {
        "n_test_labeled": int(len(y_true)),
        "n_licit": negatives,
        "n_illicit": positives,
        "threshold_chosen_on_validation_only": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, scores)) if both_classes else None,
        "pr_auc_average_precision": float(average_precision_score(y_true, scores)) if both_classes else None,
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "false_positive_rate": float(fp / negatives) if negatives else None,
        "predicted_positive_rate": float(predicted.mean()) if len(predicted) else None,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": int(negatives - fp),
        "false_negatives": int(positives - tp),
        "auc_available_both_classes": bool(both_classes),
    }


def evaluate_tables(tables: dict[str, Any], *, seed: int = 1701, train_fraction: float = 0.60, validation_fraction: float = 0.20) -> tuple[dict[str, Any], pd.DataFrame]:
    from sklearn.pipeline import make_pipeline

    X = np.asarray(tables["X"], dtype=np.float64)
    labels = np.asarray(tables["labels"], dtype=np.float64)
    steps = np.asarray(tables["time_steps"], dtype=int)
    ids = np.asarray(tables["ids"], dtype=object)
    train_t, val_t, test_t, split_info = chronological_masks(steps, train_fraction, validation_fraction)
    known = np.isfinite(labels)
    train = train_t & known
    val = val_t & known
    test = test_t & known
    y_train = labels[train].astype(int)
    y_val = labels[val].astype(int)
    y_test = labels[test].astype(int)
    if len(np.unique(y_train)) < 2:
        raise ValueError("Chronological training portion lacks licit or illicit labels")
    if len(np.unique(y_val)) < 2:
        raise ValueError("Chronological validation portion lacks licit or illicit labels; do not tune on test labels")
    if len(np.unique(y_test)) < 2:
        raise ValueError("Chronological test portion lacks licit or illicit labels; choose a different time-granularity/split before model fitting")
    X_train, X_val, X_test = X[train], X[val], X[test]
    prediction_rows: dict[str, Any] = {
        "txId": ids[test].astype(str),
        "time_step": steps[test].astype(int),
        "native_label_illicit": y_test,
    }
    model_reports: dict[str, Any] = {}

    # Supervised logistic regression: scale using the training subset only.
    logistic = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=int(seed)))
    logistic.fit(X_train, y_train)
    logistic_val = logistic.predict_proba(X_val)[:, 1]
    logistic_test = logistic.predict_proba(X_test)[:, 1]
    threshold = choose_threshold_on_validation(y_val, logistic_val)
    model_reports["supervised_logistic_regression"] = score_metrics(y_test, logistic_test, threshold)
    prediction_rows["supervised_logistic_regression_score"] = logistic_test

    # Supervised random forest, with no preprocessing learned from validation/test.
    forest = RandomForestClassifier(
        n_estimators=250, min_samples_leaf=3, max_features="sqrt", class_weight="balanced_subsample",
        random_state=int(seed), n_jobs=-1,
    )
    forest.fit(X_train, y_train)
    forest_val = forest.predict_proba(X_val)[:, 1]
    forest_test = forest.predict_proba(X_test)[:, 1]
    threshold = choose_threshold_on_validation(y_val, forest_val)
    model_reports["supervised_random_forest"] = score_metrics(y_test, forest_test, threshold)
    prediction_rows["supervised_random_forest_score"] = forest_test

    # Unsupervised outlier score trained exclusively on earlier known-licit records.
    licit_train = train & (labels == 0)
    if int(licit_train.sum()) < 10:
        raise ValueError("Not enough known-licit training records for a stable IsolationForest reference")
    scaler = StandardScaler().fit(X[licit_train])
    X_licit_train = scaler.transform(X[licit_train])
    isolation = IsolationForest(n_estimators=250, contamination="auto", random_state=int(seed), n_jobs=-1)
    isolation.fit(X_licit_train)
    if_val = -isolation.score_samples(scaler.transform(X[val]))
    if_test = -isolation.score_samples(scaler.transform(X[test]))
    threshold = choose_threshold_on_validation(y_val, if_val)
    model_reports["unsupervised_isolation_forest_licit_reference"] = score_metrics(y_test, if_test, threshold)
    prediction_rows["unsupervised_isolation_forest_score"] = if_test

    report = {
        "schema_version": "elliptic_native_label_temporal_validation_v1",
        "status": "COMPLETED_NOT_AUTOMATICALLY_ACCEPTED",
        "dataset": "Elliptic Bitcoin transaction graph",
        "dataset_description_url": OFFICIAL_DESCRIPTION_URL,
        "dataset_file_sha256": {name: sha256_file(path) for name, path in tables["files"].items()},
        "native_labels_available": True,
        "native_label_semantics": {"1": "illicit transaction", "0": "licit transaction", "unknown": "excluded from supervised metrics"},
        "label_provenance": "Native labels provided with the public Elliptic transaction dataset; not generated by this project.",
        "domain_boundary": "This is cross-domain financial-transaction graph validation. It does not validate social-media abuse or CollegeMsg natural anomalies, and its licit/illicit target is not a generic risk/impact label.",
        "graph_structure": {
            "valid_edges_used_for_time_safe_degree_features": int(tables["valid_edge_count"]),
            "edges_with_unknown_transaction_ids_ignored": int(tables["ignored_edge_count"]),
            "degree_features": ["past_log1p_in_degree", "past_log1p_out_degree"],
            "future_endpoints_excluded_from_each_node_degree": True,
        },
        "row_counts": {
            "all_transactions": int(len(ids)),
            "known_labelled_transactions": int(known.sum()),
            "unknown_label_transactions_excluded": int((~known).sum()),
            "train_labeled": int(train.sum()),
            "validation_labeled": int(val.sum()),
            "test_labeled": int(test.sum()),
        },
        "temporal_split": split_info,
        "threshold_policy": "Each threshold is chosen only from the labeled chronological validation time steps; test labels are never used for threshold selection.",
        "models": model_reports,
        "social_natural_anomaly_validation": "NOT_ESTABLISHED_DOMAIN_MISMATCH",
        "generic_learned_risk": "NOT_ESTABLISHED_LABEL_IS_TRANSACTION_ILLICITNESS_NOT_IMPACT_SEVERITY",
        "causal_mitigation_effectiveness": "NOT_EVALUATED_NO_REAL_INTERVENTIONS_PERFORMED",
        "interpretation": "Report supplies native-label external evidence for a labeled temporal graph task. Model ranking and operating-point quality must be inspected; completion alone is not a performance pass.",
    }
    return report, pd.DataFrame(prediction_rows)


def run_validation(data_dir: Path, output_dir: Path, *, seed: int = 1701, train_fraction: float = 0.60, validation_fraction: float = 0.20) -> dict[str, Any]:
    tables = load_elliptic_tables(data_dir)
    report, predictions = evaluate_tables(tables, seed=seed, train_fraction=train_fraction, validation_fraction=validation_fraction)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    report["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["output_dir"] = str(run_dir.resolve())
    report_path = run_dir / "elliptic_native_label_validation.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    predictions.to_csv(run_dir / "test_predictions.csv", index=False)
    (run_dir / "README.txt").write_text(
        "Native-label temporal validation on public Elliptic transaction graph.\n"
        "Labels: illicit transaction vs licit transaction; unknown labels are excluded.\n"
        "This is cross-domain financial-transaction validation, not social-media abuse validation.\n"
        "Thresholds were selected on chronological validation steps only.\n",
        encoding="utf-8",
    )
    print("ELLIPTIC TEMPORAL LABELED VALIDATION: COMPLETED (review metrics; not automatic scientific pass)")
    for name, metric in report["models"].items():
        print(f"{name}: ROC-AUC={metric['roc_auc']} PR-AUC={metric['pr_auc_average_precision']} F1={metric['f1']} recall={metric['recall']} FPR={metric['false_positive_rate']}")
    print(f"Report: {report_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/public/elliptic", help="Directory for the three public raw CSVs")
    parser.add_argument("--output-dir", default="research_runs/elliptic_temporal_labeled_validation")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--train-fraction", type=float, default=0.60)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    args = parser.parse_args()
    data_dir = Path(args.data_dir).expanduser()
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    try:
        report = run_validation(data_dir.resolve(), output_dir.resolve(), seed=args.seed, train_fraction=args.train_fraction, validation_fraction=args.validation_fraction)
        return 0 if report.get("status") == "COMPLETED_NOT_AUTOMATICALLY_ACCEPTED" else 2
    except (OSError, ValueError, RuntimeError, urllib.error.URLError) as exc:
        print(f"ELLIPTIC TEMPORAL LABELED VALIDATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

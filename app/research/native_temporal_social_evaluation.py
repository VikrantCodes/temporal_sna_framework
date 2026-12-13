"""Evaluate a detector score stream against independent/native temporal social labels."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from app.research.social_temporal_annotation_contract import validate_temporal_social_annotation_bundle


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def evaluate_native_temporal_social_scores(labels_csv: str | Path, score_csv: str | Path, manifest_json: str | Path, output_dir: str | Path) -> dict[str, Any]:
    labels_path, scores_path = Path(labels_csv).resolve(), Path(score_csv).resolve()
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    contract = validate_temporal_social_annotation_bundle(labels_path, manifest_json)
    labels = pd.read_csv(labels_path)
    scores = pd.read_csv(scores_path)
    if not {"window_id", "score"}.issubset(scores.columns):
        raise ValueError("score CSV must contain window_id,score; supply one detector's continuous anomaly scores")
    if scores["window_id"].isna().any() or scores["window_id"].duplicated().any():
        raise ValueError("score window_id values must be unique and non-null")
    scores["window_id"] = pd.to_numeric(scores["window_id"], errors="coerce")
    scores["score"] = pd.to_numeric(scores["score"], errors="coerce")
    if scores[["window_id", "score"]].isna().any().any() or not np.isfinite(scores[["window_id", "score"]].to_numpy(dtype=float)).all():
        raise ValueError("scores must be finite numeric values")
    scores["window_id"] = scores["window_id"].astype(int)
    joined = labels.merge(scores[["window_id", "score"]], on="window_id", how="left", validate="one_to_one")
    if joined["score"].isna().any():
        missing = joined.loc[joined["score"].isna(), "window_id"].astype(int).tolist()[:10]
        raise ValueError(f"No scores exist for independently labelled windows, examples: {missing}")
    val = joined.loc[joined["split"] == "validation"]
    test = joined.loc[joined["split"] == "test"]
    y_val, s_val = val["label"].to_numpy(dtype=int), val["score"].to_numpy(dtype=float)
    y_test, s_test = test["label"].to_numpy(dtype=int), test["score"].to_numpy(dtype=float)
    if len(np.unique(y_val)) != 2:
        raise ValueError("Validation annotations must contain positive and negative windows for threshold selection")
    if len(np.unique(y_test)) != 2:
        raise ValueError("Test annotations must contain positive and negative windows for evaluation")
    candidates = np.unique(np.concatenate(([float(s_val.min()) - 1e-12], s_val, [float(s_val.max()) + 1e-12])))
    threshold_rows = [(float(f1_score(y_val, s_val >= t, zero_division=0)), float(t)) for t in candidates]
    best_f1 = max(score for score, _ in threshold_rows)
    threshold = max(t for score, t in threshold_rows if score == best_f1)
    test_pred = (s_test >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel().tolist()
    report = {
        "schema_version": "native_temporal_social_detection_evaluation_v1",
        "status": "RESULTS_AVAILABLE_REVIEW_REQUIRED",
        "dataset_name": contract["dataset_name"], "target_name": contract["target_name"],
        "native_or_independently_annotated_temporal_labels_available": True,
        "unit_of_analysis": "temporal_event_window", "label_contract": contract,
        "score_csv": str(scores_path), "score_csv_sha256": _sha256(scores_path),
        "labels_csv_sha256": _sha256(labels_path), "manifest_sha256": _sha256(Path(manifest_json).resolve()),
        "threshold": threshold, "threshold_selection_partition": "validation_only", "test_used_for_threshold_selection": False,
        "validation": {"n": int(len(val)), "f1_at_selected_threshold": float(best_f1)},
        "test": {"n": int(len(test)), "positives": int(y_test.sum()), "negatives": int((y_test == 0).sum()),
                 "roc_auc": float(roc_auc_score(y_test, s_test)), "average_precision": float(average_precision_score(y_test, s_test)),
                 "precision": float(precision_score(y_test, test_pred, zero_division=0)), "recall": float(recall_score(y_test, test_pred, zero_division=0)),
                 "f1": float(f1_score(y_test, test_pred, zero_division=0)), "true_positive": int(tp), "false_positive": int(fp), "true_negative": int(tn), "false_negative": int(fn),
                 "false_positive_rate": float(fp / max(fp + tn, 1)), "predicted_positive_rate": float(test_pred.mean())},
        "selection_policy": "threshold maximizes validation F1; model itself is supplied as precomputed scores and is not fit by this evaluator",
        "independent_label_provenance_verified_as_declared_only": True,
        "real_world_abuse_claim_allowed_without_manual_provenance_review": False,
        "interpretation": "Metrics apply only to the target and sampled windows documented in the manifest; schema/provenance checks do not prove annotation validity or cross-platform generalization.",
    }
    pd.DataFrame({"window_id": test["window_id"].astype(int), "label": y_test, "score": s_test, "prediction": test_pred, "threshold": threshold}).to_csv(output / "native_temporal_social_test_predictions.csv", index=False)
    (output / "native_temporal_social_detection_evaluation.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    return report

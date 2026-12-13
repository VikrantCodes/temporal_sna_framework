"""Fail-closed contract for independently annotated temporal social anomaly labels.

This validates an external annotation bundle's declared provenance and chronology; it
cannot prove annotator honesty or create native labels from unlabeled public data.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

REQUIRED_MANIFEST_FIELDS = (
    "dataset_name", "source_url_or_citation", "license", "target_name",
    "target_definition", "labeling_method", "annotation_protocol",
    "split_provenance",
)


def validate_temporal_social_annotation_bundle(labels_csv: str | Path, manifest_json: str | Path) -> dict[str, Any]:
    labels_path = Path(labels_csv).expanduser().resolve()
    manifest_path = Path(manifest_json).expanduser().resolve()
    if not labels_path.is_file():
        raise FileNotFoundError(f"Temporal social-window label CSV not found: {labels_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Temporal social-window label manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Temporal annotation manifest must be a JSON object")
    missing = [field for field in REQUIRED_MANIFEST_FIELDS if not str(manifest.get(field, "")).strip()]
    if missing:
        raise ValueError(f"Temporal annotation manifest missing fields: {missing}")
    for flag in ("independent_of_model_outputs", "independent_of_synthetic_injector", "observed_or_expert_labelled_outcome"):
        if manifest.get(flag) is not True:
            raise ValueError(f"Manifest must assert {flag}=true")
    if str(manifest.get("unit_of_analysis", "")).lower() not in {"temporal_window", "event_time_window", "window"}:
        raise ValueError("unit_of_analysis must identify temporal windows, not accounts or transactions")
    if int(manifest.get("annotator_count", 0)) < 1:
        raise ValueError("annotator_count must be >= 1; anonymous/undocumented labeling is not accepted")
    labels = pd.read_csv(labels_path)
    required_cols = {"window_id", "label", "split"}
    if not required_cols.issubset(labels.columns):
        raise ValueError("window_labels.csv must contain window_id,label,split")
    if labels.empty or labels["window_id"].isna().any() or labels["window_id"].duplicated().any():
        raise ValueError("window_id values must be non-empty and unique")
    ids = pd.to_numeric(labels["window_id"], errors="coerce")
    if ids.isna().any() or not np.isfinite(ids.to_numpy(dtype=float)).all() or not np.equal(ids.to_numpy(dtype=float) % 1, 0).all():
        raise ValueError("window_id must be finite integer-valued numeric data")
    labels["window_id"] = ids.astype(int)
    labels["split"] = labels["split"].astype(str).str.strip().str.lower().replace({"val": "validation"})
    if not set(labels["split"]).issubset({"train", "validation", "test"}):
        raise ValueError("split values must be train, validation, or test")
    for split in ("train", "validation", "test"):
        selected = labels.loc[labels["split"] == split]
        if selected.empty:
            raise ValueError(f"No independently labelled windows in {split} split")
        if not set(pd.to_numeric(selected["label"], errors="coerce").dropna().unique()).issubset({0, 1}):
            raise ValueError(f"Labels in {split} must be binary 0/1")
    labels["label"] = pd.to_numeric(labels["label"], errors="coerce")
    if labels["label"].isna().any() or not set(labels["label"].unique()).issubset({0, 1}):
        raise ValueError("label values must be binary 0/1")
    # Chronological split: provided start_time is preferred; otherwise window IDs define order.
    order_col = "window_start" if "window_start" in labels.columns else "window_id"
    order = labels.copy()
    if order_col == "window_start":
        numeric_order = pd.to_numeric(order[order_col], errors="coerce")
        if numeric_order.notna().all():
            order["_order"] = numeric_order.astype(float)
        else:
            datetime_order = pd.to_datetime(order[order_col], errors="coerce", utc=True)
            if datetime_order.isna().any():
                raise ValueError("window_start must be consistently numeric or valid ISO timestamps")
            order["_order"] = datetime_order.astype("int64")
    else:
        order["_order"] = order["window_id"].astype(float)
    split_ranges = {name: (float(group["_order"].min()), float(group["_order"].max())) for name, group in order.groupby("split")}
    if not (split_ranges["train"][1] < split_ranges["validation"][0] and split_ranges["validation"][1] < split_ranges["test"][0]):
        raise ValueError("Window splits must be chronological and strictly non-overlapping")
    return {
        "schema_version": "native_temporal_social_annotation_contract_v1",
        "status": "CONTRACT_VALID_REVIEW_REQUIRED",
        "labels_path": str(labels_path), "manifest_path": str(manifest_path),
        "dataset_name": manifest["dataset_name"], "target_name": manifest["target_name"],
        "target_definition": manifest["target_definition"], "unit_of_analysis": "temporal_event_window",
        "annotator_count": int(manifest["annotator_count"]),
        "labelled_windows": int(len(labels)),
        "split_counts": {name: int((labels["split"] == name).sum()) for name in ("train", "validation", "test")},
        "positive_window_count": int((labels["label"] == 1).sum()),
        "negative_window_count": int((labels["label"] == 0).sum()),
        "independent_of_model_outputs": True, "independent_of_synthetic_injector": True,
        "model_fit_performed": False, "detection_performance_validated": False,
        "interpretation": "The contract validates declared schema/provenance only; source review and an aligned detector evaluation are still required.",
    }

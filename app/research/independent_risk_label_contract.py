"""Fail-closed contract for independently sourced risk/impact outcomes.

The contract prevents scores from the same detector, the synthetic injector, or a
relabelled illicit/licit class from being advertised as an independent impact target.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

REQUIRED_MANIFEST_FIELDS = (
    "target_name", "target_definition", "unit_of_analysis", "source_name",
    "source_url_or_citation", "labeling_method",
)


def validate_independent_risk_label_contract(labels_csv: str | Path, manifest_json: str | Path) -> dict[str, Any]:
    labels_path = Path(labels_csv).expanduser().resolve()
    manifest_path = Path(manifest_json).expanduser().resolve()
    if not labels_path.is_file():
        raise FileNotFoundError(f"Independent outcome label CSV not found: {labels_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Independent outcome label manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing = [name for name in REQUIRED_MANIFEST_FIELDS if not str(manifest.get(name, "")).strip()]
    if missing:
        raise ValueError(f"Risk label manifest missing required fields: {missing}")
    if manifest.get("independent_of_model_outputs") is not True:
        raise ValueError("Manifest must affirm independent_of_model_outputs=true")
    if manifest.get("independent_of_synthetic_injector") is not True:
        raise ValueError("Manifest must affirm independent_of_synthetic_injector=true")
    if manifest.get("observed_or_expert_labelled_outcome") is not True:
        raise ValueError("Manifest must affirm observed_or_expert_labelled_outcome=true")
    # These are classifications or synthetic detector outcomes, not measured generic impact.
    declared_target = (str(manifest.get("target_name", "")) + " " + str(manifest.get("target_definition", ""))).lower()
    prohibited_target_patterns = (
        "illicit", "licit vs", "licit-versus", "bot vs human", "bot/human",
        "account bot", "stance classification", "synthetic anomaly", "injected anomaly",
        "detector score", "anomaly score from the model",
    )
    if any(token in declared_target for token in prohibited_target_patterns):
        raise ValueError("Classification/injected/detector labels cannot be declared as a generic risk/impact target")
    unit = str(manifest["unit_of_analysis"]).strip().lower()
    if unit not in {"temporal_window", "event_time_window", "window", "incident", "service", "interaction"}:
        raise ValueError("unit_of_analysis must be a temporal window or independently measured outcome unit")

    labels = pd.read_csv(labels_path)
    if not {"window_id", "risk_score"}.issubset(labels.columns):
        raise ValueError("Outcome labels CSV must include window_id,risk_score")
    if labels.empty or labels["window_id"].isna().any() or labels["window_id"].duplicated().any():
        raise ValueError("Outcome labels require non-empty unique, non-null window_id rows")
    ids = pd.to_numeric(labels["window_id"], errors="coerce")
    scores = pd.to_numeric(labels["risk_score"], errors="coerce")
    if ids.isna().any() or scores.isna().any():
        raise ValueError("window_id and risk_score must be finite numeric fields")
    if not np.isfinite(ids.to_numpy(dtype=float)).all() or not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("window_id and risk_score must be finite")
    if not np.equal(ids.to_numpy(dtype=float) % 1, 0).all():
        raise ValueError("window_id values must be integers")
    if int(manifest.get("min_independent_labeled_windows", 10)) < 10:
        raise ValueError("min_independent_labeled_windows cannot be lower than 10")
    min_required = int(manifest.get("min_independent_labeled_windows", 10))
    if len(labels) < min_required:
        raise ValueError(f"Only {len(labels)} labels found; manifest requires at least {min_required}")

    return {
        "schema_version": "independent_risk_label_contract_v1",
        "status": "CONTRACT_VALID_FOR_RISK_TRAINING",
        "labels_path": str(labels_path),
        "manifest_path": str(manifest_path),
        "target_name": str(manifest["target_name"]),
        "target_definition": str(manifest["target_definition"]),
        "unit_of_analysis": str(manifest["unit_of_analysis"]),
        "label_source": str(manifest["source_name"]),
        "label_source_reference": str(manifest["source_url_or_citation"]),
        "labeling_method": str(manifest["labeling_method"]),
        "n_labeled_windows": int(len(labels)),
        "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "independent_of_model_outputs": True,
        "independent_of_synthetic_injector": True,
        "observed_or_expert_labelled_outcome": True,
        "model_fit_performed": False,
        "scientific_performance_validated": False,
        "interpretation": "The contract validates declared provenance and schema only; it does not verify the truth of provenance or establish model skill.",
    }

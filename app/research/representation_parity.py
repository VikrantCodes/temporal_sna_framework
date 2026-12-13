"""Auditable feature-table parity comparison against an explicit reference.

This utility does not create a baseline reference or infer one from similarly
named artifacts. A meaningful parity claim requires a separately saved feature
CSV produced by the frozen baseline on the same unchanged input and settings.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import hashlib
import json

import numpy as np
import pandas as pd

_METADATA_COLUMNS = {"window_id", "start_time", "end_time", "timestamp"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_feature_frames(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    key: str = "window_id",
    feature_columns: Iterable[str] | None = None,
    atol: float = 1e-10,
    rtol: float = 1e-8,
    max_detail_rows: int = 1000,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare identical window IDs and numeric feature values.

    Missing/extra IDs, duplicate keys, or differing feature schemas fail closed.
    NaNs compare equal only to NaNs; infinities must match exactly.
    """
    if key not in reference.columns or key not in candidate.columns:
        raise ValueError(f"both feature frames must contain key column {key!r}")
    for name, frame in (("reference", reference), ("candidate", candidate)):
        if frame[key].isna().any():
            raise ValueError(f"{name} has null {key} values")
        if frame[key].duplicated().any():
            duplicates = frame.loc[frame[key].duplicated(), key].astype(str).tolist()[:10]
            raise ValueError(f"{name} has duplicate {key} values: {duplicates}")

    if feature_columns is None:
        ref_cols = {
            c for c in reference.columns
            if c != key and c not in _METADATA_COLUMNS and pd.api.types.is_numeric_dtype(reference[c])
        }
        cand_cols = {
            c for c in candidate.columns
            if c != key and c not in _METADATA_COLUMNS and pd.api.types.is_numeric_dtype(candidate[c])
        }
        if ref_cols != cand_cols:
            raise ValueError(
                "numeric feature schema mismatch: "
                f"reference_only={sorted(ref_cols - cand_cols)}, candidate_only={sorted(cand_cols - ref_cols)}"
            )
        columns = sorted(ref_cols)
    else:
        columns = list(feature_columns)
        missing_ref = sorted(set(columns) - set(reference.columns))
        missing_cand = sorted(set(columns) - set(candidate.columns))
        if missing_ref or missing_cand:
            raise ValueError(f"feature columns missing: reference={missing_ref}, candidate={missing_cand}")
    if not columns:
        raise ValueError("no numeric feature columns selected for parity comparison")

    ref_ids = set(reference[key].tolist())
    cand_ids = set(candidate[key].tolist())
    missing_ids = sorted(ref_ids - cand_ids, key=str)
    extra_ids = sorted(cand_ids - ref_ids, key=str)
    if missing_ids or extra_ids:
        return ({
            "status": "failed_window_id_mismatch",
            "reference_rows": int(len(reference)),
            "candidate_rows": int(len(candidate)),
            "matched_window_count": int(len(ref_ids & cand_ids)),
            "missing_candidate_window_ids": [str(x) for x in missing_ids[:max_detail_rows]],
            "extra_candidate_window_ids": [str(x) for x in extra_ids[:max_detail_rows]],
            "missing_candidate_count": int(len(missing_ids)),
            "extra_candidate_count": int(len(extra_ids)),
            "feature_columns": columns,
            "atol": float(atol), "rtol": float(rtol),
            "parity_passed": False,
        }, pd.DataFrame())

    ref = reference[[key] + columns].sort_values(key).reset_index(drop=True)
    cand = candidate[[key] + columns].sort_values(key).reset_index(drop=True)
    if not ref[key].equals(cand[key]):
        # Avoid dtype-only key mismatches obscuring a genuine identity check.
        if ref[key].astype(str).tolist() != cand[key].astype(str).tolist():
            raise ValueError("window IDs could not be aligned after sorting")
    diffs: list[dict[str, Any]] = []
    per_feature: dict[str, dict[str, float | int | bool]] = {}
    all_close = True
    for col in columns:
        a = pd.to_numeric(ref[col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(cand[col], errors="coerce").to_numpy(dtype=float)
        # Coercion-created NaNs indicate non-numeric content in a selected column.
        if np.isnan(a).sum() > ref[col].isna().sum() or np.isnan(b).sum() > cand[col].isna().sum():
            raise ValueError(f"feature {col!r} contains nonnumeric values")
        close = np.isclose(a, b, atol=atol, rtol=rtol, equal_nan=True)
        finite_pair = np.isfinite(a) & np.isfinite(b)
        abs_delta = np.full(len(a), np.nan, dtype=float)
        abs_delta[finite_pair] = np.abs(a[finite_pair] - b[finite_pair])
        mismatch_idx = np.flatnonzero(~close)
        per_feature[col] = {
            "close": bool(close.all()),
            "mismatch_count": int(len(mismatch_idx)),
            "max_abs_difference": float(np.nanmax(abs_delta)) if np.isfinite(abs_delta).any() else 0.0,
            "mean_abs_difference": float(np.nanmean(abs_delta)) if np.isfinite(abs_delta).any() else 0.0,
        }
        all_close = all_close and bool(close.all())
        for i in mismatch_idx[:max_detail_rows]:
            diffs.append({
                key: ref.iloc[int(i)][key],
                "feature": col,
                "reference_value": a[int(i)] if np.isfinite(a[int(i)]) else None,
                "candidate_value": b[int(i)] if np.isfinite(b[int(i)]) else None,
                "absolute_difference": abs_delta[int(i)] if np.isfinite(abs_delta[int(i)]) else None,
                "within_tolerance": False,
            })
    report = {
        "status": "passed" if all_close else "failed_value_mismatch",
        "reference_rows": int(len(ref)),
        "candidate_rows": int(len(cand)),
        "matched_window_count": int(len(ref)),
        "feature_count": int(len(columns)),
        "feature_columns": columns,
        "atol": float(atol), "rtol": float(rtol),
        "per_feature": per_feature,
        "mismatch_cell_count": int(sum(v["mismatch_count"] for v in per_feature.values())),
        "parity_passed": bool(all_close),
        "warning": "Parity is valid only if reference was independently saved from the frozen baseline on the same unchanged input/configuration.",
    }
    return report, pd.DataFrame(diffs)


def compare_feature_csvs(
    reference_csv: str | Path,
    candidate_csv: str | Path,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-8,
) -> tuple[dict[str, Any], pd.DataFrame]:
    reference_path = Path(reference_csv)
    candidate_path = Path(candidate_csv)
    ref = pd.read_csv(reference_path)
    cand = pd.read_csv(candidate_path)
    report, details = compare_feature_frames(ref, cand, atol=atol, rtol=rtol)
    report.update({
        "reference_path": str(reference_path),
        "candidate_path": str(candidate_path),
        "reference_sha256": sha256_file(reference_path),
        "candidate_sha256": sha256_file(candidate_path),
        "reference_provenance_verified": False,
    })
    return report, details


def write_parity_report(report: dict[str, Any], details: pd.DataFrame, output_json: str | Path, output_csv: str | Path) -> None:
    json_path, csv_path = Path(output_json), Path(output_csv)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    details.to_csv(csv_path, index=False)

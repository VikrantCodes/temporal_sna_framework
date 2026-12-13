#!/usr/bin/env python3
"""Audit per-seed fused and detector evidence from saved sensitivity artifacts.

Local-only diagnostic. It does not train, tune, write project files, or send data
anywhere. Labels are taken from the sensitivity evaluation CSV and are used only
for offline analysis; the controller state records remain label-free.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DEFAULT_SUITE = Path("research_runs/suite_20261011T081934Z")
PER_WINDOW_REL = Path(
    "collective_controller/decision_sensitivity/decision_sensitivity_per_window.csv"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict) or row.get("window_id") is None:
                raise ValueError(f"Invalid state record at {path}:{line_no}")
            rows.append(row)
    return rows


def numeric_auc(labels: pd.Series, scores: pd.Series) -> float | None:
    y = pd.to_numeric(labels, errors="coerce")
    x = pd.to_numeric(scores, errors="coerce")
    valid = y.isin([0, 1]) & x.notna() & np.isfinite(x)
    y_valid = y[valid].astype(int)
    if y_valid.nunique() != 2:
        return None
    return float(roc_auc_score(y_valid, x[valid].astype(float)))


def load_seed(path: Path) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    # path: suite/seed_x/collective_controller/decision_sensitivity/file.csv
    seed = path.parents[2].name
    frame = pd.read_csv(path)
    required = {"window_id", "label", "fused_score", "policy_id", "policy_decision"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")

    # Fused scores, labels and state observables should be identical across policy
    # variants for a given window. Verify instead of silently trusting first row.
    for col in [
        "label", "fused_score", "decision_agreement", "risk_score",
        "available_detector_count", "score_detector_count", "decision_detector_count",
    ]:
        if col in frame.columns:
            unique_per_window = frame.groupby("window_id", dropna=False)[col].nunique(dropna=False)
            bad = unique_per_window[unique_per_window > 1]
            if len(bad):
                raise ValueError(
                    f"{path}: {col} differs across policy variants for windows "
                    f"{bad.index.tolist()[:8]}"
                )

    windows = (
        frame.sort_values(["window_id", "policy_id"])
        .drop_duplicates("window_id")
        .copy()
    )
    windows["window_id"] = pd.to_numeric(windows["window_id"], errors="raise").astype(int)
    labels = pd.to_numeric(windows["label"], errors="coerce")
    if not labels.dropna().isin([0, 1]).all():
        raise ValueError(f"{path}: label column contains values outside 0/1/NaN")

    states_path = path.parents[1] / "collective_states.jsonl"
    if not states_path.is_file():
        raise FileNotFoundError(f"Missing saved CollectiveState records: {states_path}")
    state_rows = load_jsonl(states_path)
    labels_by_window = dict(zip(windows["window_id"].astype(int), windows["label"]))
    evidence_rows: list[dict[str, Any]] = []
    for state in state_rows:
        wid = int(state["window_id"])
        label = labels_by_window.get(wid)
        for evidence in state.get("detector_evidence", []) or []:
            score = evidence.get("normalized_score")
            try:
                score = float(score) if score is not None and np.isfinite(float(score)) else np.nan
            except (TypeError, ValueError):
                score = np.nan
            evidence_rows.append({
                "window_id": wid,
                "label": label,
                "model_name": str(evidence.get("model_name", "<unknown>")),
                "family": str(evidence.get("family", "<unknown>")),
                "available": bool(evidence.get("available", False)),
                "score_comparable": bool(evidence.get("score_comparable", False)),
                "normalized_score": score,
                "calibration_status": str(evidence.get("calibration_status", "<missing>")),
            })
    evidence_frame = pd.DataFrame(evidence_rows)
    if not evidence_frame.empty:
        dupes = evidence_frame.duplicated(["window_id", "model_name"], keep=False)
        if dupes.any():
            duplicate_keys = evidence_frame.loc[dupes, ["window_id", "model_name"]].head(8)
            raise ValueError(
                f"{states_path}: duplicate detector/window evidence rows:\n{duplicate_keys}"
            )
    return seed, windows, evidence_frame


def print_seed_summary(seed: str, windows: pd.DataFrame, evidence: pd.DataFrame) -> None:
    labeled = windows[pd.to_numeric(windows["label"], errors="coerce").isin([0, 1])].copy()
    labeled["label"] = pd.to_numeric(labeled["label"], errors="coerce").astype(int)
    auc = numeric_auc(labeled["label"], labeled["fused_score"])
    print(f"\n=== {seed} ===")
    print(f"Unique windows: {windows['window_id'].nunique()}; labeled: {len(labeled)}; "
          f"anomalous: {(labeled['label'] == 1).sum()}; clean: {(labeled['label'] == 0).sum()}")
    print(f"Fused-score ROC-AUC: {auc:.4f}" if auc is not None else "Fused-score ROC-AUC: undefined")
    print("Fused score by label:")
    print(labeled.groupby("label")["fused_score"].agg(["mean", "std", "median", "min", "max"]).round(4).to_string())

    count_cols = [c for c in ["available_detector_count", "score_detector_count", "decision_detector_count"] if c in windows.columns]
    for col in count_cols:
        print(f"{col}: {windows[col].value_counts(dropna=False).to_dict()}")

    print("Detector-level validation ROC-AUC (normalized scores only):")
    if evidence.empty:
        print("  No detector evidence rows found in CollectiveState records.")
        return
    print(f"  Unique models: {evidence['model_name'].nunique()}; evidence rows: {len(evidence)}")
    rows = []
    for model, group in evidence.groupby("model_name", sort=True):
        usable = group[
            group["available"]
            & group["score_comparable"]
            & group["normalized_score"].notna()
            & group["label"].isin([0, 1])
        ].copy()
        auc_model = numeric_auc(usable["label"], usable["normalized_score"]) if len(usable) else None
        statuses = ",".join(sorted(group["calibration_status"].dropna().astype(str).unique()))
        families = ",".join(sorted(group["family"].dropna().astype(str).unique()))
        n_windows = int(group["window_id"].nunique())
        n_available = int(group.drop_duplicates("window_id")["available"].sum())
        n_comparable = int(group.drop_duplicates("window_id")["score_comparable"].sum())
        rows.append({
            "model_name": model,
            "family": families,
            "available_pct": 100.0 * n_available / n_windows if n_windows else np.nan,
            "comparable_pct": 100.0 * n_comparable / n_windows if n_windows else np.nan,
            "n_scored_labeled": len(usable),
            "roc_auc": auc_model,
            "calibration_status": statuses,
            "mean_score_clean": pd.to_numeric(usable.loc[usable["label"] == 0, "normalized_score"], errors="coerce").mean(),
            "mean_score_anomaly": pd.to_numeric(usable.loc[usable["label"] == 1, "normalized_score"], errors="coerce").mean(),
        })
    model_summary = pd.DataFrame(rows).sort_values("roc_auc", ascending=False, na_position="last")
    print(model_summary.round(4).to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    args = parser.parse_args()
    root = args.suite
    if not root.exists():
        raise FileNotFoundError(root)
    paths = sorted(root.glob(f"seed_*/{PER_WINDOW_REL.as_posix()}"))
    if len(paths) < 2:
        raise SystemExit(f"Expected at least 2 per-window CSVs under {root}; found {len(paths)}")

    runs: dict[str, pd.DataFrame] = {}
    for path in paths:
        seed, windows, evidence = load_seed(path)
        if seed in runs:
            raise ValueError(f"Duplicate seed identifier derived from paths: {seed}")
        runs[seed] = windows.set_index("window_id").sort_index()
        print_seed_summary(seed, windows, evidence)

    print("\n=== CROSS-SEED COMPARISON ===")
    compared_columns = [
        "fused_score", "decision_agreement", "risk_score",
        "available_detector_count", "score_detector_count", "decision_detector_count",
    ]
    for (left_seed, left), (right_seed, right) in combinations(sorted(runs.items()), 2):
        common = left.index.intersection(right.index)
        print(f"\n{left_seed} vs {right_seed}: {len(common)} common window IDs")
        if len(common) == 0:
            continue
        a = left.loc[common]
        b = right.loc[common]
        if "label" in a.columns and "label" in b.columns:
            la = pd.to_numeric(a["label"], errors="coerce").to_numpy(float)
            lb = pd.to_numeric(b["label"], errors="coerce").to_numpy(float)
            valid = np.isfinite(la) & np.isfinite(lb)
            print(f"Label agreement: {np.mean(la[valid] == lb[valid]):.1%} (n={int(valid.sum())})" if valid.any() else "Label agreement: no common labeled windows")
        for col in compared_columns:
            if col not in a.columns or col not in b.columns:
                continue
            x = pd.to_numeric(a[col], errors="coerce").to_numpy(float)
            y = pd.to_numeric(b[col], errors="coerce").to_numpy(float)
            valid = np.isfinite(x) & np.isfinite(y)
            if not valid.any():
                print(f"{col}: no comparable values")
                continue
            close_rate = float(np.isclose(x[valid], y[valid]).mean())
            mae = float(np.mean(np.abs(x[valid] - y[valid])))
            corr = None
            if valid.sum() > 1 and np.std(x[valid]) > 0 and np.std(y[valid]) > 0:
                corr = float(np.corrcoef(x[valid], y[valid])[0, 1])
            corr_text = f"{corr:.4f}" if corr is not None else "undefined"
            print(f"{col}: close={close_rate:.1%}; MAE={mae:.6f}; correlation={corr_text}; n={int(valid.sum())}")

    print("\nAudit complete. This script only reads saved artifacts; no policies were selected or files modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

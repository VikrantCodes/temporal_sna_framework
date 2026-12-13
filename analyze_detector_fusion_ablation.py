#!/usr/bin/env python3
"""Offline detector/fusion ablation audit for saved CollectiveState artifacts.

Read-only diagnostic. It evaluates individual normalized detector scores and
several score-combination ablations on existing labelled validation artifacts.
It never selects a policy, alters scores, writes project state, or executes actions.

Important: ROC-AUC values are descriptive development metrics. If variants are
compared and one is later selected, selection must be recorded and that frozen
choice must be tested on untouched held-out seeds/windows.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PER_WINDOW_REL = Path(
    "collective_controller/decision_sensitivity/decision_sensitivity_per_window.csv"
)


def _auc(labels: Iterable[Any], scores: Iterable[Any]) -> float | None:
    y = pd.to_numeric(pd.Series(list(labels)), errors="coerce")
    x = pd.to_numeric(pd.Series(list(scores)), errors="coerce")
    valid = y.isin([0, 1]) & x.notna() & np.isfinite(x)
    if not valid.any() or y[valid].nunique() != 2:
        return None
    return float(roc_auc_score(y[valid].astype(int), x[valid].astype(float)))


def family_balanced_score(
    score_frame: pd.DataFrame,
    model_families: dict[str, str],
    *,
    excluded_models: set[str] | None = None,
    excluded_families: set[str] | None = None,
) -> pd.Series:
    """Mean within each remaining family, then mean across families.

    This mirrors the family-balanced score aggregation in EvidenceFusion when
    all participating model weights are equal and all scores are comparable.
    Missing scores are skipped at the model and family level.
    """
    excluded_models = excluded_models or set()
    excluded_families = excluded_families or set()
    family_scores: dict[str, pd.Series] = {}
    for model in score_frame.columns:
        if model in excluded_models:
            continue
        family = model_families.get(model, model.split(".", 1)[0])
        if family in excluded_families:
            continue
        family_scores.setdefault(family, []).append(score_frame[model])
    if not family_scores:
        return pd.Series(np.nan, index=score_frame.index, dtype=float)
    family_means = []
    for series_list in family_scores.values():
        block = pd.concat(series_list, axis=1)
        family_means.append(block.mean(axis=1, skipna=True))
    return pd.concat(family_means, axis=1).mean(axis=1, skipna=True)


def equal_model_score(score_frame: pd.DataFrame, excluded_models: set[str] | None = None) -> pd.Series:
    excluded_models = excluded_models or set()
    cols = [c for c in score_frame.columns if c not in excluded_models]
    if not cols:
        return pd.Series(np.nan, index=score_frame.index, dtype=float)
    return score_frame[cols].mean(axis=1, skipna=True)


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_annotations(seed_dir: Path) -> dict[int, list[str]]:
    candidates = [
        seed_dir / "benchmark" / "window_annotations.json",
        seed_dir / "benchmark" / "annotations.json",
        seed_dir / "benchmark" / "window_annotations.jsonl",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        if path.suffix == ".jsonl":
            items = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        items.append(json.loads(line))
        else:
            payload = _read_json(path)
            if isinstance(payload, dict):
                items = payload.get("annotations", payload.get("window_annotations", payload))
            else:
                items = payload
        if isinstance(items, dict):
            iterable = []
            for key, val in items.items():
                if isinstance(val, dict):
                    val = {"window_id": val.get("window_id", key), **val}
                else:
                    val = {"window_id": key, "anomaly_types": val}
                iterable.append(val)
            items = iterable
        result: dict[int, list[str]] = {}
        if not isinstance(items, list):
            continue
        for row in items:
            if not isinstance(row, dict) or row.get("window_id") is None:
                continue
            types = row.get("anomaly_types", row.get("families", [])) or []
            if isinstance(types, str):
                types = [types]
            result[int(row["window_id"])] = sorted({str(x) for x in types})
        if result:
            return result
    return {}


def load_seed(per_window_path: Path) -> dict[str, Any]:
    seed_dir = per_window_path.parents[2]
    seed_name = seed_dir.name
    frame = pd.read_csv(per_window_path)
    required = {"window_id", "label", "fused_score", "policy_id", "policy_decision"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{per_window_path}: missing columns {sorted(missing)}")

    for col in ["label", "fused_score"]:
        n = frame.groupby("window_id", dropna=False)[col].nunique(dropna=False)
        if (n > 1).any():
            raise ValueError(f"{per_window_path}: {col} differs across policies for some windows")
    windows = frame.sort_values(["window_id", "policy_id"]).drop_duplicates("window_id").copy()
    windows["window_id"] = pd.to_numeric(windows["window_id"], errors="raise").astype(int)
    windows["label"] = pd.to_numeric(windows["label"], errors="coerce")

    states_path = seed_dir / "collective_controller" / "collective_states.jsonl"
    if not states_path.is_file():
        raise FileNotFoundError(f"Missing CollectiveState file: {states_path}")
    evidence_rows = []
    with states_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                state = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {states_path}:{line_no}: {exc}") from exc
            if not isinstance(state, dict) or state.get("window_id") is None:
                raise ValueError(f"Invalid state at {states_path}:{line_no}")
            wid = int(state["window_id"])
            for e in state.get("detector_evidence", []) or []:
                if not isinstance(e, dict):
                    continue
                score = e.get("normalized_score")
                try:
                    score = float(score) if score is not None and np.isfinite(float(score)) else np.nan
                except (TypeError, ValueError):
                    score = np.nan
                evidence_rows.append({
                    "window_id": wid,
                    "model_name": str(e.get("model_name", "<unknown>")),
                    "family": str(e.get("family", str(e.get("model_name", "unknown")).split(".", 1)[0])),
                    "available": bool(e.get("available", False)),
                    "score_comparable": bool(e.get("score_comparable", False)),
                    "normalized_score": score,
                    "calibration_status": str(e.get("calibration_status", "<missing>")),
                })
    evidence = pd.DataFrame(evidence_rows)
    if evidence.empty:
        raise ValueError(f"No detector_evidence records found in {states_path}")
    duplicate = evidence.duplicated(["window_id", "model_name"], keep=False)
    if duplicate.any():
        sample = evidence.loc[duplicate, ["window_id", "model_name"]].head(10)
        raise ValueError(f"Duplicate detector/window rows in {states_path}:\n{sample}")

    label_map = windows.set_index("window_id")["label"]
    evidence["label"] = evidence["window_id"].map(label_map)
    evidence = evidence[
        evidence["available"] & evidence["score_comparable"]
        & evidence["normalized_score"].notna()
        & evidence["label"].isin([0, 1])
    ].copy()
    scores = evidence.pivot(index="window_id", columns="model_name", values="normalized_score")
    family_vals = evidence.groupby("model_name")["family"].unique()
    model_families: dict[str, str] = {}
    for model, vals in family_vals.items():
        if len(vals) != 1:
            raise ValueError(f"Detector {model} has inconsistent family labels: {vals}")
        model_families[str(model)] = str(vals[0])
    label_series = windows.set_index("window_id")["label"]
    common_ids = scores.index.intersection(label_series.index)
    scores = scores.loc[common_ids].sort_index()
    labels = label_series.loc[common_ids]
    fused = windows.set_index("window_id").loc[common_ids, "fused_score"]

    annotations = _load_annotations(seed_dir)
    return {
        "seed": seed_name,
        "seed_dir": seed_dir,
        "windows": windows,
        "scores": scores,
        "labels": labels,
        "saved_fused": fused,
        "model_families": model_families,
        "annotations": annotations,
    }


def _metric_row(seed: str, method: str, labels: pd.Series, scores: pd.Series) -> dict[str, Any]:
    y = pd.to_numeric(labels, errors="coerce")
    x = pd.to_numeric(scores, errors="coerce")
    valid = y.isin([0, 1]) & x.notna() & np.isfinite(x)
    y_valid, x_valid = y[valid].astype(int), x[valid].astype(float)
    auc = _auc(y_valid, x_valid) if len(y_valid) else None
    clean_mean = float(x_valid[y_valid == 0].mean()) if (y_valid == 0).any() else None
    anomaly_mean = float(x_valid[y_valid == 1].mean()) if (y_valid == 1).any() else None
    return {
        "seed": seed,
        "method": method,
        "n_scored": int(len(y_valid)),
        "n_anomalous": int((y_valid == 1).sum()),
        "n_clean": int((y_valid == 0).sum()),
        "roc_auc": auc,
        "mean_score_clean": clean_mean,
        "mean_score_anomaly": anomaly_mean,
    }


def analyze_one(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    seed = data["seed"]
    scores: pd.DataFrame = data["scores"]
    labels: pd.Series = data["labels"].loc[scores.index]
    families: dict[str, str] = data["model_families"]
    rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []

    # Saved fused score and every individual detector.
    saved_fused = data["saved_fused"].loc[scores.index]
    rows.append(_metric_row(seed, "saved_collective_fused_score", labels, saved_fused))
    for model in scores.columns:
        rows.append(_metric_row(seed, f"detector:{model}", labels, scores[model]))
        usable = scores[model].notna() & labels.isin([0, 1])
        local = _metric_row(seed, f"detector:{model}", labels[usable], scores.loc[usable, model])
        model_rows.append({**local, "family": families.get(model, "unknown")})

    rows.append(_metric_row(seed, "equal_weight_all_models", labels, equal_model_score(scores)))
    reproduced = family_balanced_score(scores, families)
    rows.append(_metric_row(seed, "reconstructed_family_balanced", labels, reproduced))

    saved_valid = pd.to_numeric(saved_fused, errors="coerce").notna() & reproduced.notna()
    reconstruction = {
        "seed": seed,
        "n_common_score_windows": int(saved_valid.sum()),
        "saved_vs_reconstructed_family_balanced_mae": float(
            np.mean(np.abs(saved_fused[saved_valid] - reproduced[saved_valid]))
        ) if saved_valid.any() else None,
        "saved_vs_reconstructed_family_balanced_correlation": float(
            np.corrcoef(saved_fused[saved_valid], reproduced[saved_valid])[0, 1]
        ) if saved_valid.sum() > 1 and saved_fused[saved_valid].std() > 0 and reproduced[saved_valid].std() > 0 else None,
        "model_count": int(scores.shape[1]),
        "family_count": len(set(families.values())),
    }

    # Leave-one-model-out variants of the current family-balanced formula.
    for model in scores.columns:
        variant = family_balanced_score(scores, families, excluded_models={str(model)})
        rows.append(_metric_row(seed, f"family_balanced_without_model:{model}", labels, variant))

    # Leave-one-family-out variants. These are diagnostics, not automatic recommendations.
    for family in sorted(set(families.values())):
        variant = family_balanced_score(scores, families, excluded_families={family})
        rows.append(_metric_row(seed, f"family_balanced_without_family:{family}", labels, variant))

    # Per-family AUC against clean windows only, if annotations were saved.
    ann: dict[int, list[str]] = data["annotations"]
    if ann:
        rows_by_id = labels.to_dict()
        for family in sorted({t for types in ann.values() for t in types}):
            selected_ids = [
                int(wid) for wid, label in rows_by_id.items()
                if (label == 0) or (label == 1 and family in ann.get(int(wid), []))
            ]
            fam_labels = labels.loc[selected_ids]
            fam_saved = saved_fused.loc[selected_ids]
            rows.append(_metric_row(seed, f"family:{family}:saved_collective_fused_score_vs_clean", fam_labels, fam_saved))
            for model in scores.columns:
                rows.append(_metric_row(seed, f"family:{family}:detector:{model}_vs_clean", fam_labels, scores.loc[selected_ids, model]))

    return rows, model_rows, reconstruction


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True, help="Existing suite directory, e.g. research_runs/suite_...")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <suite>/detector_fusion_ablation_audit)")
    args = parser.parse_args()
    suite = args.suite
    if not suite.is_dir():
        raise SystemExit(f"Suite directory does not exist: {suite}")
    files = sorted(suite.glob(f"seed_*/{PER_WINDOW_REL.as_posix()}"))
    if len(files) < 2:
        raise SystemExit(f"Expected at least 2 per-window summaries under {suite}; found {len(files)}")

    out_dir = args.output_dir or suite / "detector_fusion_ablation_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    method_rows: list[dict[str, Any]] = []
    detector_rows: list[dict[str, Any]] = []
    reconstruction_rows: list[dict[str, Any]] = []
    run_summaries = []
    loaded = {}
    for path in files:
        data = load_seed(path)
        if data["seed"] in loaded:
            raise ValueError(f"Duplicate seed identifier: {data['seed']}")
        loaded[data["seed"]] = data
        rows, models, reconstruction = analyze_one(data)
        method_rows.extend(rows)
        detector_rows.extend(models)
        reconstruction_rows.append(reconstruction)
        run_summaries.append({
            "seed": data["seed"],
            "n_windows": int(data["windows"]["window_id"].nunique()),
            "n_labeled": int(data["labels"].isin([0, 1]).sum()),
            "n_anomalous": int((data["labels"] == 1).sum()),
            "n_clean": int((data["labels"] == 0).sum()),
            "model_count": int(data["scores"].shape[1]),
            "families": sorted(set(data["model_families"].values())),
            "family_annotations_available": bool(data["annotations"]),
        })

    per_seed = pd.DataFrame(method_rows)
    per_seed.to_csv(out_dir / "fusion_ablation_per_seed.csv", index=False)
    detector_per_seed = pd.DataFrame(detector_rows)
    detector_per_seed.to_csv(out_dir / "detector_auc_per_seed.csv", index=False)
    pd.DataFrame(reconstruction_rows).to_csv(out_dir / "fusion_reconstruction_check.csv", index=False)

    # Aggregate metrics by mean/std across runs, not pooling repeated window IDs.
    metric_cols = ["roc_auc", "mean_score_clean", "mean_score_anomaly"]
    grouped = per_seed.groupby("method", dropna=False)[metric_cols].agg(["mean", "std", "min", "max"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    n_runs = per_seed.groupby("method")["seed"].nunique().rename("development_runs_n")
    aggregate = grouped.join(n_runs).reset_index()
    aggregate.to_csv(out_dir / "fusion_ablation_aggregate.csv", index=False)

    report = {
        "suite": str(suite),
        "output_dir": str(out_dir),
        "runs": run_summaries,
        "run_count": len(loaded),
        "unique_common_window_ids_across_all_runs": len(
            set.intersection(*[set(d["scores"].index.astype(int)) for d in loaded.values()])
        ),
        "method_comparison_policy": "diagnostic_only_no_auto_selection",
        "labels_used_for": "offline evaluation metrics only; not written into controller states",
        "repeated_seed_window_ids_warning": (
            "When window IDs overlap across seeds, do not pool the repeated windows as independent observations. "
            "Aggregate within-seed metrics and treat fixed target locations as a limitation."
        ),
        "outputs": {
            "per_seed": str(out_dir / "fusion_ablation_per_seed.csv"),
            "aggregate": str(out_dir / "fusion_ablation_aggregate.csv"),
            "detector_auc": str(out_dir / "detector_auc_per_seed.csv"),
            "reconstruction_check": str(out_dir / "fusion_reconstruction_check.csv"),
        },
    }
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Fusion ablation audit complete for {len(loaded)} development runs.")
    print(f"Methods per run: {per_seed.groupby('seed')['method'].nunique().to_dict()}")
    print(f"Output directory: {out_dir}")
    print(f"Aggregate: {out_dir / 'fusion_ablation_aggregate.csv'}")
    print(f"Reconstruction check: {out_dir / 'fusion_reconstruction_check.csv'}")
    print("No detector weights or policies were changed or selected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

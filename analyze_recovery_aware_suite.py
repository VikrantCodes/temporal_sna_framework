#!/usr/bin/env python3
"""Post-hoc recovery-aware evaluation for an existing research suite.

Reads completed seed-run artifacts only. It does not rerun models, alter labels,
select thresholds, or change model/policy configuration. Existing thresholded
predictions are retained; new metrics separately compare isolated active
anomaly windows against stable-clean controls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.research.recovery_aware_evaluation import (
    build_temporal_window_roles,
    recovery_adjusted_family_metrics,
    recovery_adjusted_overall_metrics,
    recovery_aware_operating_rates,
)
from app.research.score_audit import audit_score_orientation


TRADITIONAL_COLUMNS = {
    "traditional.zscore": ("zscore_score", "zscore_alert"),
    "traditional.ewma": ("ewma_score", "ewma_alert"),
    "traditional.fusion": ("fusion_score", "fusion_alert"),
}


def load_json(path: Path, required: bool = True) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _numeric_summary(frame: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    available = [col for col in metrics if col in frame.columns]
    grouped = frame.groupby(keys, dropna=False)[available].agg(["mean", "std", "min", "max", "count"])
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index()


def analyze_seed(seed_dir: Path, output_dir: Path) -> dict[str, Any]:
    annotations = load_json(seed_dir / "benchmark" / "window_annotations.json")
    injection_records = load_json(seed_dir / "benchmark" / "injections.json")
    split = load_json(seed_dir / "evaluation" / "split.json")
    protocol = load_json(seed_dir / "evaluation" / "temporal_protocol_audit.json")
    summary = load_json(seed_dir / "summary.json")

    labels = np.asarray([float(row.get("positive", 0)) for row in annotations], dtype=float)
    forward_support = int(
        protocol.get("recovery_horizon_after_injection_windows")
        or protocol.get("max_forward_support_after_injection", 0)
    )
    # Tolerance provenance is recorded in the merged run manifest. Fall back to
    # the project's benchmark default only when it is missing from old artifacts.
    manifest = load_json(seed_dir / "manifest.json", required=False) or {}
    config = manifest.get("config", {}) if isinstance(manifest, dict) else {}
    tolerance = int((config.get("benchmark", {}) or {}).get("tolerance", 2))

    role_frame, overlap_frame, role_audit = build_temporal_window_roles(
        annotations, injection_records, tolerance=tolerance, forward_support=forward_support,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    role_frame.to_csv(output_dir / "temporal_episode_roles.csv", index=False)
    overlap_frame.to_csv(output_dir / "temporal_episode_interference.csv", index=False)
    (output_dir / "temporal_episode_interference.json").write_text(
        json.dumps(role_audit, indent=2, sort_keys=True), encoding="utf-8",
    )

    if not isinstance(split, dict) or not isinstance(split.get("validation"), list) or not isinstance(split.get("test"), list):
        raise ValueError(f"invalid evaluation/split.json: {seed_dir}")
    split_map = {
        "validation": np.asarray(split["validation"], dtype=int),
        "test": np.asarray(split["test"], dtype=int),
    }

    model_meta = summary.get("models", {}) if isinstance(summary, dict) else {}
    detector_items: list[tuple[str, str, np.ndarray, np.ndarray, float | None]] = []

    traditional_path = seed_dir / "baseline" / "traditional_baseline_scores.csv"
    if traditional_path.is_file():
        frame = pd.read_csv(traditional_path).sort_values("window_id").reset_index(drop=True)
        for name, (score_col, alert_col) in TRADITIONAL_COLUMNS.items():
            if score_col in frame and alert_col in frame:
                detector_items.append((
                    name, "traditional", frame[score_col].to_numpy(dtype=float),
                    frame[alert_col].to_numpy(dtype=int), None,
                ))

    models_dir = seed_dir / "models"
    for path in sorted(models_dir.glob("*_scores.csv")) if models_dir.is_dir() else []:
        frame = pd.read_csv(path).sort_values("window_id").reset_index(drop=True)
        if "score" not in frame:
            continue
        model_name = path.name.removesuffix("_scores.csv").replace("_", ".")
        # Recover model names safely from the configured run summary; replacing
        # all underscores would corrupt names that include underscores internally.
        matching_names = [
            name for name in model_meta
            if str(name).replace(".", "_") + "_scores.csv" == path.name
        ]
        if matching_names:
            model_name = matching_names[0]
        threshold = (model_meta.get(model_name) or {}).get("threshold")
        if threshold is None:
            continue
        scores = frame["score"].to_numpy(dtype=float)
        alerts = (np.isfinite(scores) & (scores >= float(threshold))).astype(int)
        detector_items.append((model_name, str((model_meta.get(model_name) or {}).get("family", "learned")), scores, alerts, float(threshold)))

    family_rows: list[dict[str, Any]] = []
    overall_rows: list[dict[str, Any]] = []
    operating_rows: list[dict[str, Any]] = []
    stable_orientation_rows: list[dict[str, Any]] = []
    stable_val_idx = np.asarray([
        i for i in split_map["validation"]
        if role_frame.iloc[int(i)]["temporal_role"] in {"active_anomaly", "stable_clean"}
    ], dtype=int)

    for detector, family, scores, alerts, threshold in detector_items:
        if len(scores) != len(annotations):
            raise ValueError(f"score length mismatch for {detector}: {len(scores)} vs {len(annotations)}")
        declared_direction = str((model_meta.get(detector) or {}).get("score_direction", "higher_is_more_anomalous"))
        # Native baseline metadata has fixed higher-is-more-anomalous semantics.
        stable_orientation_rows.append(audit_score_orientation(
            scores, labels, stable_val_idx, detector=detector,
            declared_direction=declared_direction,
        ))
        for split_name, indices in split_map.items():
            for row in recovery_adjusted_family_metrics(
                scores, labels, annotations, role_frame, indices,
                threshold=threshold, alerts=alerts,
            ):
                family_rows.append({
                    "seed": seed_dir.name, "model": detector, "model_family": family,
                    "split": split_name, **row,
                })
            overall_rows.append({
                "seed": seed_dir.name, "model": detector, "model_family": family,
                "split": split_name,
                **recovery_adjusted_overall_metrics(
                    scores, labels, role_frame, indices,
                    threshold=threshold, alerts=alerts,
                ),
            })
            operating_rows.extend({
                "seed": seed_dir.name, **row,
            } for row in recovery_aware_operating_rates(
                detector, alerts, role_frame, indices, split=split_name,
            ))

    pd.DataFrame(family_rows).to_csv(output_dir / "recovery_adjusted_family_metrics.csv", index=False)
    pd.DataFrame(overall_rows).to_csv(output_dir / "recovery_adjusted_overall_metrics.csv", index=False)
    pd.DataFrame(operating_rows).to_csv(output_dir / "recovery_aware_operating_rates.csv", index=False)
    pd.DataFrame(stable_orientation_rows).to_csv(output_dir / "score_orientation_stable_clean.csv", index=False)
    report = {
        "status": "complete" if detector_items else "failed_no_score_artifacts",
        "seed": seed_dir.name,
        "detectors_evaluated_n": len(detector_items),
        "forward_support_windows": forward_support,
        "tolerance_windows": tolerance,
        "role_counts": role_audit.get("role_counts", {}),
        "active_recovery_overlap_windows_n": role_audit.get("active_recovery_overlap_windows_n", 0),
        "family_metric_rows_n": len(family_rows),
        "overall_metric_rows_n": len(overall_rows),
        "thresholds_changed": False,
        "models_rerun": False,
        "scientific_claim_guard": "diagnostic post-hoc metrics only; does not select models or policies",
        "output_dir": str(output_dir),
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "seed": seed_dir.name,
        "output_dir": str(output_dir),
        "status": report["status"],
        "role_counts": report["role_counts"],
        "active_recovery_overlap_windows_n": report["active_recovery_overlap_windows_n"],
        "family_rows": family_rows,
        "overall_rows": overall_rows,
        "operating_rows": operating_rows,
        "orientation_rows": stable_orientation_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_dir", help="Completed research_runs/suite_* directory")
    parser.add_argument("--output-dir", default=None, help="Defaults to <suite_dir>/recovery_aware_analysis_v1")
    args = parser.parse_args()
    suite = Path(args.suite_dir)
    output = Path(args.output_dir) if args.output_dir else suite / "recovery_aware_analysis_v1"
    output.mkdir(parents=True, exist_ok=True)

    seeds = sorted(p for p in suite.glob("seed_*") if p.is_dir())
    if not seeds and (suite / "benchmark" / "window_annotations.json").is_file():
        seeds = [suite]
    if not seeds:
        raise SystemExit(f"No seed runs or standalone run found under {suite}")

    results = [analyze_seed(seed, output / seed.name) for seed in seeds]
    nonempty = [r for r in results if r["status"] == "complete"]

    def combine(rows_key: str, filename: str, keys: list[str], metrics: list[str]) -> None:
        frames = [pd.DataFrame(r[rows_key]) for r in nonempty if r[rows_key]]
        if not frames:
            return
        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv(output / f"{filename}_per_seed.csv", index=False)
        _numeric_summary(combined, keys, metrics).to_csv(output / f"{filename}_aggregate.csv", index=False)

    combine(
        "family_rows", "recovery_adjusted_family_metrics",
        ["split", "anomaly_type", "model"],
        ["roc_auc", "pr_auc", "precision", "recall", "f1", "false_alarm_rate",
         "n_isolated_positive_windows", "n_stable_clean_negative_windows"],
    )
    combine(
        "overall_rows", "recovery_adjusted_overall_metrics", ["split", "model"],
        ["roc_auc", "pr_auc", "precision", "recall", "f1", "false_alarm_rate",
         "n_isolated_active_positive_windows", "n_stable_clean_negative_windows"],
    )
    combine(
        "operating_rows", "recovery_aware_operating_rates", ["split", "detector", "temporal_role"],
        ["windows_n", "alerts_n", "alert_rate"],
    )
    combine(
        "orientation_rows", "score_orientation_stable_clean", ["detector"],
        ["validation_roc_auc_declared_direction", "validation_roc_auc_reversed_diagnostic_only",
         "n_validation_clean", "n_validation_anomalous"],
    )

    suite_report = {
        "schema_version": "recovery_aware_suite_analysis_v1",
        "suite_dir": str(suite),
        "output_dir": str(output),
        "seed_runs_n": len(results),
        "successful_analysis_runs_n": len(nonempty),
        "seed_results": [
            {k: v for k, v in r.items() if k not in {"family_rows", "overall_rows", "operating_rows", "orientation_rows"}}
            for r in results
        ],
        "thresholds_changed": False,
        "models_rerun": False,
        "policy_selected": False,
        "scientific_claim_guard": "post-hoc stable-clean diagnostic; use validation only for future selection and treat already inspected test metrics as development diagnostics",
    }
    (output / "suite_report.json").write_text(json.dumps(suite_report, indent=2), encoding="utf-8")
    print(json.dumps(suite_report, indent=2))
    return 0 if len(nonempty) == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())

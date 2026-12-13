#!/usr/bin/env python3
"""Evaluate controlled synthetic anomaly transfer from a source run to public temporal target runs.

Source training and threshold calibration use only the source run's train/validation labels.
Target metrics use only the target run's test-partition synthetic-injection labels. This is a
controlled cross-dataset transfer experiment, not native/natural anomaly validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_run_inputs(run_dir: Path, *, target: bool) -> tuple[Any, Any, dict[str, Any]]:
    import pandas as pd

    features_path = run_dir / "representation" / "features.csv"
    annotations_path = run_dir / "benchmark" / "window_annotations.json"
    split_path = run_dir / "evaluation" / "split.json"
    for path in (features_path, annotations_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(f"required run artifact missing: {path}")

    features = pd.read_csv(features_path)
    if "window_id" not in features.columns or features["window_id"].isna().any() or features["window_id"].duplicated().any():
        raise ValueError(f"{features_path}: window_id must be present, unique and non-null")
    feature_ids = pd.to_numeric(features["window_id"], errors="raise").astype(int).tolist()
    annotation_payload = read_json(annotations_path)
    if not isinstance(annotation_payload, list):
        raise ValueError(f"{annotations_path}: expected a JSON array of window annotations")
    label_by_id: dict[int, int] = {}
    for item in annotation_payload:
        if not isinstance(item, dict) or "window_id" not in item:
            continue
        value = item.get("positive", item.get("label"))
        if value not in (0, 1, False, True):
            continue
        wid = int(item["window_id"])
        label_by_id[wid] = int(value)

    split = read_json(split_path)
    if not isinstance(split, dict):
        raise ValueError(f"{split_path}: expected split mapping")
    required_splits = ["train", "validation"] + (["test"] if target else [])
    for name in required_splits:
        if not isinstance(split.get(name), list) or not split[name]:
            raise ValueError(f"{split_path}: required split {name!r} is missing/empty")

    def ids_for_split(name: str) -> list[int]:
        result: list[int] = []
        for raw_idx in split[name]:
            idx = int(raw_idx)
            if idx < 0 or idx >= len(feature_ids):
                raise ValueError(f"{split_path}: {name} index {idx} is outside the feature table")
            wid = feature_ids[idx]
            if wid not in label_by_id:
                raise ValueError(f"{annotations_path}: no synthetic annotation for feature window_id={wid}")
            result.append(wid)
        return result

    train_ids = ids_for_split("train")
    val_ids = ids_for_split("validation")
    if target:
        eval_ids = ids_for_split("test")
        labels = pd.DataFrame([{"window_id": wid, "label": label_by_id[wid]} for wid in eval_ids])
    else:
        labels = pd.DataFrame(
            [{"window_id": wid, "label": label_by_id[wid], "split": split_name}
             for split_name, ids in (("train", train_ids), ("validation", val_ids)) for wid in ids]
        )
    info = {
        "run_dir": str(run_dir.resolve()),
        "features_path": str(features_path.resolve()),
        "features_sha256": sha256_file(features_path),
        "annotations_path": str(annotations_path.resolve()),
        "annotations_sha256": sha256_file(annotations_path),
        "split_path": str(split_path.resolve()),
        "feature_rows": int(len(features)),
        "feature_columns": [str(x) for x in features.columns],
        "native_anomaly_labels_available": False,
        "label_source": "framework-controlled synthetic injection annotations",
        "source_train_windows": len(train_ids) if not target else None,
        "source_validation_windows": len(val_ids) if not target else None,
        "target_test_windows": len(eval_ids) if target else None,
        "target_test_positive_windows": int(labels["label"].sum()) if target else None,
    }
    return features, labels, info


def run_controlled_transfer(source_run: Path, target_suite: Path, *, max_false_alarm_rate: float = 0.20, n_estimators: int = 300, random_state: int = 42) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    from app.research.cross_dataset_evaluation import evaluate_cross_dataset_frames

    source_run = source_run.expanduser().resolve()
    target_suite = target_suite.expanduser().resolve()
    source_features, source_labels, source_info = load_run_inputs(source_run, target=False)
    if "summary.json" not in {p.name for p in source_run.iterdir() if p.is_file()}:
        raise FileNotFoundError(f"source run summary missing: {source_run / 'summary.json'}")
    source_summary = read_json(source_run / "summary.json")
    source_dataset_id = str((source_summary or {}).get("dataset_name") or (source_summary or {}).get("dataset") or "higgs_source")
    if isinstance(source_dataset_id, dict):
        source_dataset_id = str(source_dataset_id.get("name", "higgs_source"))

    suite_summary_path = target_suite / "suite_summary.json"
    if not suite_summary_path.is_file():
        raise FileNotFoundError(f"target suite_summary.json missing: {suite_summary_path}")
    suite_summary = read_json(suite_summary_path)
    members = suite_summary.get("members", []) if isinstance(suite_summary, dict) else []
    if not isinstance(members, list) or not members:
        raise ValueError("target suite has no member runs")

    per_seed: list[dict[str, Any]] = []
    prediction_frames = []
    failures: list[dict[str, str]] = []
    for member in members:
        run_id = str(member.get("run_id", "")) if isinstance(member, dict) else ""
        if not run_id:
            continue
        target_run = target_suite / run_id
        try:
            target_features, target_labels, target_info = load_run_inputs(target_run, target=True)
            target_dataset_id = f"snap_collegemsg_test_seed_{member.get('seed', run_id)}"
            report, predictions = evaluate_cross_dataset_frames(
                source_features,
                source_labels,
                target_features,
                target_labels,
                source_dataset_id=source_dataset_id,
                target_dataset_id=target_dataset_id,
                max_false_alarm_rate=float(max_false_alarm_rate),
                n_estimators=int(n_estimators),
                random_state=int(random_state),
            )
            if not report.get("target_labels_used_for_tuning") is False:
                raise RuntimeError("cross-dataset evaluator did not confirm target labels were excluded from tuning")
            per_seed.append({
                "seed": member.get("seed"),
                "target_run_id": run_id,
                "status": "complete",
                "source": source_info,
                "target": target_info,
                "evaluation": report,
            })
            predictions.insert(0, "target_seed", member.get("seed"))
            prediction_frames.append(predictions)
        except Exception as exc:
            failures.append({"target_run_id": run_id, "error": f"{type(exc).__name__}: {exc}"})

    metric_names = ("precision", "recall", "f1", "pr_auc", "roc_auc", "false_alarm_rate", "false_alarm_count", "tp", "fp", "tn", "fn")
    aggregate: dict[str, Any] = {}
    for metric in metric_names:
        vals = [item["evaluation"].get("target_evaluation_metrics", {}).get(metric) for item in per_seed]
        numeric = [float(value) for value in vals if value is not None and math.isfinite(float(value))]
        aggregate[metric] = {
            "n": len(numeric),
            "mean": float(statistics.mean(numeric)) if numeric else None,
            "sample_std": float(statistics.stdev(numeric)) if len(numeric) > 1 else (0.0 if numeric else None),
        }

    result = {
        "schema_version": "controlled_synthetic_cross_dataset_generalization_v1",
        "status": "COMPLETE_REVIEW_REQUIRED" if per_seed and not failures else "PARTIAL_FAILURE" if per_seed else "FAIL",
        "source_dataset_id": source_dataset_id,
        "target_dataset": "SNAP CollegeMsg public temporal network",
        "source_run": source_info,
        "target_suite": str(target_suite),
        "successful_target_seeds": len(per_seed),
        "requested_target_seeds": len(members),
        "label_provenance": "synthetic injection labels in both source and target runs; neither source dataset provides native anomaly ground truth for this experiment",
        "protocol": "fit IsolationForest on clean source-training windows; select threshold on source validation only under configured FAR cap; evaluate on target-test windows only; no target tuning",
        "source_threshold_tuning_used_target_data": False,
        "per_seed": per_seed,
        "target_metric_mean_std_across_seeds": aggregate,
        "failures": failures,
        "limitations": [
            "This validates transfer under the configured synthetic injector, not detection of naturally occurring anomalies.",
            "The source and target feature contracts must match exactly; schema mismatch is treated as failure, not silently patched.",
            "Target labels are used only to score the target test split and are never used to fit or calibrate the model.",
            "Three injection seeds are development evidence, not a substitute for naturally labeled external data or an untouched confirmatory study.",
        ],
    }
    target_suite.mkdir(parents=True, exist_ok=True)
    report_path = target_suite / "controlled_synthetic_cross_dataset_generalization.json"
    report_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_csv(target_suite / "controlled_synthetic_cross_dataset_predictions.csv", index=False)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Clean or synthetic-benchmark HIGGS source run folder containing representation/features.csv, benchmark/window_annotations.json and evaluation/split.json")
    parser.add_argument("--target-suite", required=True, help="Public CollegeMsg suite folder containing seed_* runs")
    parser.add_argument("--max-false-alarm-rate", type=float, default=0.20)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    report = run_controlled_transfer(Path(args.source_run), Path(args.target_suite), max_false_alarm_rate=args.max_false_alarm_rate, n_estimators=args.n_estimators, random_state=args.random_state)
    print("CONTROLLED SYNTHETIC CROSS-DATASET GENERALIZATION:", report["status"])
    print("Successful target seeds:", report["successful_target_seeds"], "/", report["requested_target_seeds"])
    print("Report:", Path(args.target_suite).expanduser().resolve() / "controlled_synthetic_cross_dataset_generalization.json")
    for failure in report["failures"]:
        print("FAILED:", failure["target_run_id"], failure["error"])
    return 0 if report["status"] == "COMPLETE_REVIEW_REQUIRED" else 2


if __name__ == "__main__":
    raise SystemExit(main())

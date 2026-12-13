#!/usr/bin/env python3
"""Run a local source-to-target anomaly generalization evaluation.

The same Isolation Forest is fit on clean source-training windows, calibrated
only on source-validation labels, and applied unchanged to the independent
labeled target dataset. Target labels are used only for final metrics.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.research.cross_dataset_evaluation import evaluate_cross_dataset_frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-features", required=True)
    parser.add_argument("--source-labels", required=True, help="CSV with window_id,label,split=train|validation|test")
    parser.add_argument("--target-features", required=True)
    parser.add_argument("--target-labels", required=True, help="Independent target labels CSV with window_id,label")
    parser.add_argument("--source-dataset-id", required=True)
    parser.add_argument("--target-dataset-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-false-alarm-rate", type=float, default=0.20)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report, predictions = evaluate_cross_dataset_frames(
        pd.read_csv(args.source_features),
        pd.read_csv(args.source_labels),
        pd.read_csv(args.target_features),
        pd.read_csv(args.target_labels),
        source_dataset_id=args.source_dataset_id,
        target_dataset_id=args.target_dataset_id,
        max_false_alarm_rate=args.max_false_alarm_rate,
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )
    report["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["input_paths"] = {
        "source_features": str(Path(args.source_features)),
        "source_labels": str(Path(args.source_labels)),
        "target_features": str(Path(args.target_features)),
        "target_labels": str(Path(args.target_labels)),
    }
    report["target_labels_used_for_selection"] = False
    report["same_fitted_source_model_applied_to_target"] = True
    (output / "cross_dataset_generalization.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    predictions.to_csv(output / "cross_dataset_predictions.csv", index=False)
    print(json.dumps({
        "status": report.get("status", "complete"),
        "source_dataset_id": args.source_dataset_id,
        "target_dataset_id": args.target_dataset_id,
        "source_validation_metrics": report.get("source_validation_metrics_at_selected_threshold"),
        "target_metrics": report.get("target_evaluation_metrics"),
        "output_dir": str(output),
        "warning": "A valid execution does not itself prove generalization; interpret target metrics with target dataset provenance and label quality.",
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

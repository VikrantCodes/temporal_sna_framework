#!/usr/bin/env python3
"""Evaluate one saved anomaly score stream against independently labelled temporal social windows."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from app.research.native_temporal_social_evaluation import evaluate_native_temporal_social_scores

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", required=True); parser.add_argument("--score-csv", required=True); parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--output-dir", default="research_runs/native_temporal_social_validation")
    args = parser.parse_args()
    output = Path(args.output_dir).expanduser(); output = output if output.is_absolute() else ROOT / output
    try: report = evaluate_native_temporal_social_scores(args.labels_csv, args.score_csv, args.manifest_json, output)
    except Exception as exc:
        report = {"schema_version":"native_temporal_social_detection_evaluation_v1", "status":"BLOCKED_OR_FAILED", "error":f"{type(exc).__name__}: {exc}", "model_fit_performed":False}
        output.mkdir(parents=True, exist_ok=True); (output / "native_temporal_social_detection_evaluation.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print(f"NATIVE TEMPORAL SOCIAL EVALUATION: {report['status']}")
    print(f"Report: {output / 'native_temporal_social_detection_evaluation.json'}")
    return 0 if report.get("status") == "RESULTS_AVAILABLE_REVIEW_REQUIRED" else 2
if __name__ == "__main__": raise SystemExit(main())

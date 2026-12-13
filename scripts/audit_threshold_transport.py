#!/usr/bin/env python3
"""Read-only audit of validation-calibrated thresholds transported to test scores.

This script does not tune thresholds and never uses test labels to choose an
operating point. It explains cases where a threshold selected on validation
produces no alerts (or an unexpectedly high/low alert rate) on the test split.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None


def _float(value: Any) -> float | None:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {k: None for k in ("min", "p50", "p90", "p95", "p99", "max", "mean", "sd")}
    ordered = sorted(values)

    def quantile(q: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        pos = q * (len(ordered) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return ordered[lo]
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

    return {
        "min": ordered[0], "p50": quantile(0.50), "p90": quantile(0.90),
        "p95": quantile(0.95), "p99": quantile(0.99), "max": ordered[-1],
        "mean": statistics.mean(ordered),
        "sd": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
    }


def _metrics(scores: list[float], labels: list[int], threshold: float) -> dict[str, Any]:
    pairs = [(s, y) for s, y in zip(scores, labels) if math.isfinite(s) and y in (0, 1)]
    if not pairs:
        return {"n": 0, "positives": 0, "negatives": 0, "predicted_positive": 0,
                "precision": None, "recall": None, "f1": None, "false_positive_rate": None}
    tp = fp = tn = fn = 0
    for score, label in pairs:
        pred = int(score >= threshold)
        if label == 1 and pred:
            tp += 1
        elif label == 0 and pred:
            fp += 1
        elif label == 0:
            tn += 1
        else:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "n": len(pairs), "positives": tp + fn, "negatives": fp + tn,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "predicted_positive": tp + fp, "predicted_positive_rate": (tp + fp) / len(pairs),
        "precision": precision, "recall": recall, "f1": f1, "false_positive_rate": fpr,
    }


def _metrics_from_alerts(scores: list[float], labels: list[int | None], alerts: list[int | None]) -> dict[str, Any]:
    pairs = [(s, y, a) for s, y, a in zip(scores, labels, alerts)
             if math.isfinite(s) and y in (0, 1) and a in (0, 1)]
    if not pairs:
        return {"n": 0, "positives": 0, "negatives": 0, "predicted_positive": 0,
                "precision": None, "recall": None, "f1": None, "false_positive_rate": None}
    tp = fp = tn = fn = 0
    for _score, label, alert in pairs:
        if label == 1 and alert == 1:
            tp += 1
        elif label == 0 and alert == 1:
            fp += 1
        elif label == 0:
            tn += 1
        else:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"n": len(pairs), "positives": tp + fn, "negatives": fp + tn,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "predicted_positive": tp + fp, "predicted_positive_rate": (tp + fp) / len(pairs),
            "precision": precision, "recall": recall, "f1": f1, "false_positive_rate": fpr}


def _audit_traditional_native(
    run_dir: Path, model_name: str, model: dict[str, Any], partitions: dict[str, list[int]]
) -> tuple[dict[str, Any] | None, str | None]:
    """Audit the traditional detectors from their shared native-score artifact.

    Traditional Z-score/EWMA/fusion intentionally use native detector alert logic
    and therefore do not have per-model calibrated threshold files under models/.
    """
    columns = {
        "traditional.zscore": ("zscore_score", "zscore_alert"),
        "traditional.ewma": ("ewma_score", "ewma_alert"),
        "traditional.fusion": ("fusion_score", "fusion_alert"),
    }
    if model_name not in columns:
        return None, None
    candidate_paths = [
        run_dir / "baseline" / "traditional_baseline_scores.csv",
        run_dir / "traditional_baseline_scores.csv",
    ]
    if not any(path.is_file() for path in candidate_paths):
        matches = sorted(run_dir.rglob("traditional_baseline_scores.csv"))
        if matches:
            candidate_paths = matches
    score_file = next((path for path in candidate_paths if path.is_file()), None)
    if score_file is None:
        return {"model": model_name, "status": "missing_native_baseline_artifact",
                "family": "traditional", "threshold": None, "threshold_transport_applicable": False,
                "warnings": [], "issues": ["shared baseline/traditional_baseline_scores.csv missing"]}, \
               f"{model_name}: shared baseline/traditional_baseline_scores.csv missing"
    score_col, alert_col = columns[model_name]
    try:
        with score_file.open("r", newline="", encoding="utf-8-sig") as stream:
            source_rows = list(csv.DictReader(stream))
    except (OSError, UnicodeError, csv.Error) as exc:
        message = f"{model_name}: unable to read native baseline artifact: {exc}"
        return {"model": model_name, "status": "unreadable_native_baseline_artifact",
                "family": "traditional", "threshold": None, "threshold_transport_applicable": False,
                "warnings": [], "issues": [message]}, message
    if not source_rows:
        message = f"{model_name}: shared traditional baseline artifact is empty"
        return {"model": model_name, "status": "empty_native_baseline_artifact",
                "family": "traditional", "threshold": None, "threshold_transport_applicable": False,
                "warnings": [], "issues": [message]}, message

    all_scores = [_float(row.get(score_col)) for row in source_rows]
    all_alerts = []
    all_labels = []
    for row in source_rows:
        alert_value = _float(row.get(alert_col))
        label_value = _float(row.get("label"))
        all_alerts.append(int(alert_value) if alert_value in (0.0, 1.0) else None)
        all_labels.append(int(label_value) if label_value in (0.0, 1.0) else None)
    split_rows: dict[str, dict[str, Any]] = {}
    for split_name in ("validation", "test"):
        indices = partitions[split_name]
        out_of_range = [idx for idx in indices if idx >= len(source_rows)]
        chosen = [idx for idx in indices if idx < len(source_rows)]
        scores = [all_scores[idx] if all_scores[idx] is not None else float("nan") for idx in chosen]
        labels = [all_labels[idx] for idx in chosen]
        alerts = [all_alerts[idx] for idx in chosen]
        finite_scores = [score for score in scores if math.isfinite(score)]
        metric = _metrics_from_alerts(scores, labels, alerts)
        split_rows[split_name] = {
            "n_indices": len(indices), "n_finite_scores": len(finite_scores),
            "score_stats": _stats(finite_scores), "above_threshold_count": None,
            "threshold_metrics": metric, "native_alert_count": metric.get("predicted_positive"),
            "positive_labels": sum(label == 1 for label in labels),
            "negative_labels": sum(label == 0 for label in labels),
        }
        if out_of_range:
            split_rows[split_name]["index_error_count"] = len(out_of_range)
    return {
        "model": model_name, "status": "native_alert_logic", "family": model.get("family", "traditional"),
        "threshold": None, "threshold_source": "native_detector_decision",
        "threshold_transport_applicable": False, "fit_policy": None,
        "score_artifact": str(score_file.relative_to(run_dir)) if score_file.is_relative_to(run_dir) else str(score_file),
        "score_rows": len(source_rows), "validation": split_rows["validation"], "test": split_rows["test"],
        "warnings": [], "note": "Evaluated using the stored native alert column; no threshold transfer is applicable.",
    }, None


def _load_score_rows(path: Path) -> list[tuple[float, int | None]]:
    rows: list[tuple[float, int | None]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            score = _float(row.get("score"))
            label_float = _float(row.get("label"))
            label = int(label_float) if label_float in (0.0, 1.0) else None
            rows.append((score if score is not None else float("nan"), label))
    return rows


def audit_run(run_dir: Path) -> dict[str, Any]:
    summary = _read_json(run_dir / "summary.json")
    split = _read_json(run_dir / "evaluation" / "split.json")
    if not isinstance(summary, dict) or not isinstance(split, dict):
        return {"run_dir": str(run_dir), "status": "FAIL", "issues": ["summary.json or evaluation/split.json missing/invalid"], "models": []}
    model_map = summary.get("models")
    if not isinstance(model_map, dict):
        return {"run_dir": str(run_dir), "status": "FAIL", "issues": ["summary.models missing"], "models": []}

    partitions = {}
    for name in ("validation", "test"):
        raw = split.get(name, [])
        partitions[name] = [int(i) for i in raw if isinstance(i, int) and not isinstance(i, bool) and i >= 0] if isinstance(raw, list) else []

    rows_out: list[dict[str, Any]] = []
    issues: list[str] = []
    for model_name, model in sorted(model_map.items()):
        if not isinstance(model, dict) or model.get("status") in {"disabled", "failed"}:
            continue
        if model_name in {"traditional.zscore", "traditional.ewma", "traditional.fusion"}:
            native_row, native_issue = _audit_traditional_native(run_dir, str(model_name), model, partitions)
            if native_row is not None:
                rows_out.append(native_row)
            if native_issue:
                issues.append(native_issue)
            continue
        score_path = run_dir / "models" / f"{str(model_name).replace('.', '_')}_scores.csv"
        if not score_path.is_file():
            issues.append(f"{model_name}: score artifact missing")
            rows_out.append({"model": model_name, "status": "missing_scores", "score_artifact": str(score_path)})
            continue
        try:
            score_rows = _load_score_rows(score_path)
        except (OSError, UnicodeError, csv.Error) as exc:
            issues.append(f"{model_name}: unable to read score artifact: {exc}")
            continue
        if not score_rows:
            issues.append(f"{model_name}: empty score artifact")
            continue
        threshold = _float(model.get("threshold"))
        if threshold is None:
            calibration = model.get("calibration") or {}
            threshold = _float(calibration.get("threshold")) if isinstance(calibration, dict) else None
        if threshold is None:
            issues.append(f"{model_name}: no finite stored threshold")
            continue
        split_rows: dict[str, dict[str, Any]] = {}
        for split_name in ("validation", "test"):
            indices = partitions[split_name]
            if any(idx >= len(score_rows) for idx in indices):
                issues.append(f"{model_name}: {split_name} split index exceeds score artifact length")
                split_rows[split_name] = {"n": 0, "score_stats": _stats([]), "threshold_metrics": _metrics([], [], threshold)}
                continue
            chosen = [score_rows[idx] for idx in indices]
            finite_pairs = [(score, label) for score, label in chosen if math.isfinite(score)]
            finite_scores = [score for score, _label in finite_pairs]
            metrics_labels = [int(label) if label in (0, 1) else -1 for _score, label in finite_pairs]
            labels = [int(label) for _score, label in finite_pairs if label in (0, 1)]
            metrics = _metrics(finite_scores, metrics_labels, threshold)
            split_rows[split_name] = {
                "n_indices": len(indices), "n_finite_scores": len(finite_scores),
                "score_stats": _stats(finite_scores), "above_threshold_count": sum(s >= threshold for s in finite_scores),
                "threshold_metrics": metrics,
                "positive_labels": sum(label == 1 for label in labels),
                "negative_labels": sum(label == 0 for label in labels),
            }
        val = split_rows["validation"]
        test = split_rows["test"]
        val_stats = val.get("score_stats", {})
        test_stats = test.get("score_stats", {})
        warnings: list[str] = []
        test_metrics = test.get("threshold_metrics", {})
        val_metrics = val.get("threshold_metrics", {})
        if test_metrics.get("positives", 0) > 0 and test_metrics.get("predicted_positive", 0) == 0:
            warnings.append("zero test alerts despite test positives; threshold did not transfer to the test-score distribution")
        if test_stats.get("max") is not None and threshold > float(test_stats["max"]):
            warnings.append("stored threshold is above the maximum test score")
        if val_metrics.get("predicted_positive", 0) == 0 and val_metrics.get("positives", 0) > 0:
            warnings.append("validation operating point already predicts no positives")
        rows_out.append({
            "model": model_name, "status": str(model.get("status", "not_reported")),
            "family": model.get("family"), "threshold": threshold,
            "threshold_source": model.get("threshold_source") or (model.get("calibration") or {}).get("method"),
            "fit_policy": (model.get("fit_audit") or {}).get("policy") if isinstance(model.get("fit_audit"), dict) else None,
            "score_artifact": str(score_path.relative_to(run_dir)),
            "score_rows": len(score_rows), "validation": val, "test": test,
            "warnings": warnings,
        })
    return {
        "schema_version": "temporal_sna_threshold_transport_audit_v1",
        "run_dir": str(run_dir.resolve()), "run_id": summary.get("run_id"),
        "run_status": summary.get("status"), "contract_status": (summary.get("execution_contract") or {}).get("overall_status") if isinstance(summary.get("execution_contract"), dict) else None,
        "thresholds_modified": False, "test_labels_used_for_threshold_selection": False,
        "model_count_audited": len(rows_out), "issues": issues, "models": rows_out,
        "status": "FAIL" if issues else ("WARN" if any(m.get("warnings") for m in rows_out) else "PASS"),
        "interpretation": "Diagnostic only. No threshold is changed; validation selects an operating point and test is used only to assess transport. Traditional Z-score/EWMA/fusion are evaluated from their shared native-alert artifact and are excluded from calibrated-threshold transport checks.",
    }


def audit_suite(suite_root: Path) -> dict[str, Any]:
    runs = []
    for summary_path in sorted(suite_root.rglob("summary.json")):
        if summary_path.parent == suite_root:
            continue
        result = audit_run(summary_path.parent)
        runs.append(result)
    issues = [f"{r['run_dir']}: {issue}" for r in runs for issue in r.get("issues", [])]
    warning_count = sum(len(m.get("warnings", [])) for r in runs for m in r.get("models", []))
    if not runs:
        issues.append("no per-run summary files discovered")
    return {
        "schema_version": "temporal_sna_threshold_transport_suite_audit_v1",
        "suite_root": str(suite_root.resolve()), "run_count": len(runs), "issues": issues,
        "warning_count": warning_count, "runs": runs,
        "status": "FAIL" if issues else ("WARN" if warning_count else "PASS"),
        "interpretation": "A WARN indicates threshold transport or calibration concerns, not a code failure. Test labels are never used to choose a threshold.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, help="Research suite directory")
    parser.add_argument("--output-dir", required=True, help="Separate output directory for JSON and CSV reports")
    args = parser.parse_args()
    root = Path(args.suite).resolve()
    if not root.is_dir():
        parser.error(f"suite directory does not exist: {root}")
    result = audit_suite(root)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "threshold_transport_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = []
    for run in result["runs"]:
        for model in run.get("models", []):
            for split_name in ("validation", "test"):
                split = model.get(split_name, {})
                met = split.get("threshold_metrics", {})
                stats = split.get("score_stats", {})
                rows.append({
                    "run_dir": run["run_dir"], "run_id": run.get("run_id"), "model": model.get("model"),
                    "family": model.get("family"), "split": split_name, "status": model.get("status"),
                    "threshold": model.get("threshold"), "threshold_source": model.get("threshold_source"),
                    "n": met.get("n"), "positives": met.get("positives"), "predicted_positive": met.get("predicted_positive"),
                    "precision": met.get("precision"), "recall": met.get("recall"), "f1": met.get("f1"),
                    "false_positive_rate": met.get("false_positive_rate"),
                    "score_min": stats.get("min"), "score_p50": stats.get("p50"), "score_p90": stats.get("p90"),
                    "score_p95": stats.get("p95"), "score_p99": stats.get("p99"), "score_max": stats.get("max"),
                    "above_threshold_count": split.get("above_threshold_count"),
                    "warnings": "; ".join(model.get("warnings", [])),
                })
    out_csv = out / "threshold_transport_by_model_split.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        fields = list(rows[0]) if rows else ["run_dir", "run_id", "model", "split"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("THRESHOLD TRANSPORT AUDIT:", result["status"])
    print("Runs:", result["run_count"], "Warnings:", result["warning_count"])
    for run in result["runs"]:
        print(f"RUN {run.get('run_id')}: {run['status']}")
        for model in run.get("models", []):
            warning_text = "; ".join(model.get("warnings", [])) or "none"
            test_metrics = model.get("test", {}).get("threshold_metrics", {})
            print(f"  {model.get('model')}: threshold={model.get('threshold')} test_alerts={test_metrics.get('predicted_positive')} test_recall={test_metrics.get('recall')} warnings={warning_text}")
    if result["issues"]:
        print("Issues:")
        for issue in result["issues"]:
            print(" -", issue)
    print("Reports:", out)
    return 2 if result["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())

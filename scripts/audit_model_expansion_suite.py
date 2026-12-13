#!/usr/bin/env python3
"""Audit per-model execution and test metrics for a Temporal SNA model suite.

Reads execution_contract.json as the source of execution status and reads only
one requested evaluation split from evaluation/model_comparison.csv. It never
changes artifacts, tunes thresholds, or selects a winning model.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

DEFAULT_MODELS = [
    "ml.isolation_forest", "ml.one_class_svm", "ml.local_outlier_factor",
    "ml.change_point_cusum", "ml.histogram_outlier_score",
    "dl.lstm_autoencoder", "dl.gru_autoencoder", "dl.tcn_autoencoder",
    "dl.transformer_autoencoder", "gnn.temporal_gnn",
    "gnn.sparse_attention_temporal",
]
METRIC_ALIASES = {
    "roc_auc": ("roc_auc", "roc_auc_score"),
    "pr_auc": ("pr_auc", "average_precision", "avg_precision"),
    "precision": ("precision",),
    "recall": ("recall",),
    "f1": ("f1", "f1_score"),
    "false_positive_rate": ("false_positive_rate", "false_alarm_rate", "fpr"),
    "threshold": ("threshold", "decision_threshold"),
    "n": ("n", "n_samples", "n_test"),
    "positives": ("positives", "n_positives"),
    "false_alarm_count": ("false_alarm_count", "fp", "false_positives"),
}


def safe_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, UnicodeError):
        return None


def maybe_float(value: Any) -> float | None:
    try:
        if value is None or str(value).strip() == "":
            return None
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _first_numeric(row: dict[str, Any], metric: str) -> float | None:
    for key in METRIC_ALIASES.get(metric, (metric,)):
        value = maybe_float(row.get(key))
        if value is not None:
            return value
    return None


def _read_metric_rows(path: Path, split: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return result
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                name = str(row.get("model") or row.get("model_name") or row.get("detector") or "").strip()
                if not name:
                    continue
                row_split = str(row.get("split") or "").strip().lower()
                if row_split and row_split != split:
                    continue
                # One row per model/split is expected. If malformed duplicates
                # exist, retain the last row but report duplicate names upstream.
                result[name] = row
    except (OSError, UnicodeError, csv.Error):
        return {}
    return result


def _run_seed(run_dir: Path, summary: dict[str, Any], manifest: dict[str, Any] | None) -> int | str | None:
    match = re.search(r"seed[_-]?(\d+)", run_dir.name, re.I)
    if match:
        return int(match.group(1))
    for container in (summary, manifest or {}):
        for key in ("seed", "seed_value", "seed_override"):
            value = container.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return None


def discover_runs(root: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for summary_path in sorted(root.rglob("summary.json")):
        if summary_path.parent == root:
            continue
        summary = safe_json(summary_path)
        if summary is None:
            continue
        run_dir = summary_path.parent
        contract = safe_json(run_dir / "execution_contract.json")
        if contract is None:
            embedded = summary.get("execution_contract")
            contract = embedded if isinstance(embedded, dict) else {}
        manifest = safe_json(run_dir / "manifest.json")
        if not (contract or isinstance(summary.get("models"), dict)):
            continue
        runs.append({
            "run_dir": run_dir,
            "summary": summary,
            "contract": contract or {},
            "manifest": manifest or {},
            "seed": _run_seed(run_dir, summary, manifest),
            "metric_rows": _read_metric_rows(run_dir / "evaluation" / "model_comparison.csv", "test"),
        })
    return runs


def build_audit(root: Path, split: str, log_path: Path | None = None) -> dict[str, Any]:
    suite_report = safe_json(root / "suite_report.json") or {}
    runs = discover_runs(root)
    model_runs: dict[str, list[dict[str, Any]]] = {}
    run_rows: list[dict[str, Any]] = []
    hard_issues: list[str] = []

    for run in runs:
        run_dir: Path = run["run_dir"]
        summary: dict[str, Any] = run["summary"]
        contract: dict[str, Any] = run["contract"]
        contract_models = contract.get("models", {}) if isinstance(contract.get("models"), dict) else {}
        summary_models = summary.get("models", {}) if isinstance(summary.get("models"), dict) else {}
        metric_rows = run["metric_rows"] if split == "test" else _read_metric_rows(
            run_dir / "evaluation" / "model_comparison.csv", split
        )
        names = sorted(set(DEFAULT_MODELS) | set(contract_models) | set(summary_models) | set(metric_rows))
        model_rows: list[dict[str, Any]] = []
        incomplete: list[str] = []
        for name in names:
            cmodel = contract_models.get(name, {}) if isinstance(contract_models.get(name, {}), dict) else {}
            smodel = summary_models.get(name, {}) if isinstance(summary_models.get(name, {}), dict) else {}
            status = str(cmodel.get("status", smodel.get("status", "not_reported")))
            enabled = bool(cmodel.get("enabled", smodel.get("enabled", False)))
            score_rel = cmodel.get("score_artifact") or f"models/{str(name).replace('.', '_')}_scores.csv"
            score_path = run_dir / str(score_rel)
            actual_score_exists = score_path.is_file()
            if cmodel.get("score_artifact_exists") is False:
                contract_score_exists = False
            elif cmodel.get("score_artifact_exists") is True:
                contract_score_exists = True
            else:
                contract_score_exists = actual_score_exists
            fit_audit = smodel.get("fit_audit", {}) if isinstance(smodel.get("fit_audit"), dict) else {}
            fit_policy = cmodel.get("fit_partition") or fit_audit.get("policy")
            metric_row = metric_rows.get(name)
            metrics: dict[str, float] = {}
            if metric_row is not None:
                for metric in METRIC_ALIASES:
                    value = _first_numeric(metric_row, metric)
                    if value is not None:
                        metrics[metric] = value
            row = {
                "model": name,
                "enabled": enabled,
                "status": status,
                "reason": cmodel.get("reason", smodel.get("error")),
                "score_artifact": str(score_rel),
                "score_artifact_exists_in_contract": contract_score_exists,
                "score_artifact_exists_on_disk": actual_score_exists,
                "fit_partition": fit_policy,
                "threshold_source": cmodel.get("standalone_threshold_source", smodel.get("threshold_source")),
                "controller_threshold_source": cmodel.get("controller_decision_threshold_source", smodel.get("controller_decision_threshold_source")),
                "metrics_split": split if metric_row is not None else None,
                "metric_row_status": (metric_row or {}).get("status"),
                "metrics": metrics,
            }
            model_rows.append(row)
            if enabled:
                model_runs.setdefault(name, []).append(row)
                if status != "complete" or not actual_score_exists:
                    incomplete.append(name)
        if incomplete:
            hard_issues.extend(f"{run_dir.name}:enabled_models_incomplete_or_missing_scores:{','.join(incomplete)}" for _ in [0])
        contract_status = contract.get("overall_status", summary.get("status", "unknown"))
        run_rows.append({
            "run_dir": str(run_dir), "seed": run["seed"],
            "run_status": summary.get("status"), "contract_status": contract_status,
            "n_windows": summary.get("n_windows"), "enabled_models": sum(bool(r["enabled"]) for r in model_rows),
            "enabled_models_complete_with_score_artifact": sum(bool(r["enabled"]) and r["status"] == "complete" and r["score_artifact_exists_on_disk"] for r in model_rows),
            "incomplete_models": incomplete,
            "models": model_rows,
        })

    aggregate: list[dict[str, Any]] = []
    for name in sorted(model_runs):
        rows = model_runs[name]
        item: dict[str, Any] = {
            "model": name,
            "enabled_runs": len(rows),
            "statuses": {},
            "score_artifacts_present_runs": sum(bool(r["score_artifact_exists_on_disk"]) for r in rows),
            "fit_partitions": sorted({str(r["fit_partition"]) for r in rows if r["fit_partition"] is not None}),
            "metrics": {},
        }
        for row in rows:
            status = str(row["status"])
            item["statuses"][status] = item["statuses"].get(status, 0) + 1
        for metric in METRIC_ALIASES:
            vals = [r["metrics"][metric] for r in rows if metric in r["metrics"]]
            if vals:
                item["metrics"][metric] = {
                    "n": len(vals),
                    "mean": round(statistics.mean(vals), 6),
                    "sample_sd": round(statistics.stdev(vals), 6) if len(vals) > 1 else None,
                    "values_by_run": [round(v, 6) for v in vals],
                }
        aggregate.append(item)

    log_info: dict[str, Any] = {"path": str(log_path) if log_path else None, "determinism_warning_count": None, "deterministic_cpu_fallback_count": None}
    if log_path and log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        log_info["determinism_warning_count"] = len(re.findall(r"does not have a deterministic implementation|nondeterministic", text, re.I))
        log_info["deterministic_cpu_fallback_count"] = len(re.findall(r"falling back from MPS to CPU because index_add aggregation is not deterministic", text, re.I))

    summary = suite_report.get("summary", {}) if isinstance(suite_report.get("summary"), dict) else {}
    return {
        "schema_version": "temporal_sna_model_expansion_audit_v2",
        "suite_path": str(root),
        "execution_state": suite_report.get("execution_state"),
        "research_state": suite_report.get("research_state"),
        "suite_hard_failures_n": len(suite_report.get("hard_failures", []) or []),
        "suite_summary": summary,
        "evaluation_split": split,
        "run_count": len(run_rows),
        "runs": run_rows,
        "model_aggregates": aggregate,
        "issues": hard_issues,
        "log_audit": log_info,
        "interpretation_note": "Metrics are read from the specified evaluation split. Means and standard deviations are across available per-run metrics; this tool does not tune thresholds, pool predictions, or select a winner.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, help="Suite root directory")
    parser.add_argument("--split", choices=("validation", "test"), default="test", help="Model comparison split to report (default: test)")
    parser.add_argument("--log", default=None, help="Optional run log used to count MPS nondeterminism and CPU-fallback messages")
    parser.add_argument("--output-json", default=None, help="Optional path for a machine-readable audit result; original run artifacts are never modified")
    args = parser.parse_args()
    root = Path(args.suite).resolve()
    if not root.is_dir():
        print(f"ERROR: suite directory does not exist: {root}", file=sys.stderr)
        return 2
    log_path = Path(args.log).resolve() if args.log else None
    result = build_audit(root, args.split, log_path)
    if result["run_count"] == 0:
        print("ERROR: no per-run summaries with execution metadata found.", file=sys.stderr)
        return 2
    print(f"Suite: {result['suite_path']}")
    print(f"Execution state: {result.get('execution_state')}")
    print(f"Research state: {result.get('research_state')}")
    print(f"Run count: {result['run_count']} | metrics split: {args.split}")
    print(f"Suite hard failures: {result['suite_hard_failures_n']}")
    print("\n=== PER-RUN MODEL EXECUTION ===")
    for run in result["runs"]:
        print(f"\nRUN {run['seed'] if run['seed'] is not None else Path(run['run_dir']).name} | status={run['run_status']} | contract={run['contract_status']} | windows={run['n_windows']}")
        for model in run["models"]:
            if not model["enabled"]:
                continue
            metric_text = json.dumps(model["metrics"], sort_keys=True)
            print(f"  {model['model']}: status={model['status']}; score={model['score_artifact']} exists={model['score_artifact_exists_on_disk']}; fit={model['fit_partition']}; {args.split}_metrics={metric_text}")
    print("\n=== AGGREGATE METRICS (mean and sample SD across per-run values) ===")
    for model in result["model_aggregates"]:
        print(f"{model['model']}: statuses={model['statuses']}; scores={model['score_artifacts_present_runs']}/{model['enabled_runs']}; metrics={json.dumps(model['metrics'], sort_keys=True)}")
    if result["log_audit"]["determinism_warning_count"] is not None:
        print(f"\nDeterminism warnings: {result['log_audit']['determinism_warning_count']}")
        print(f"Deterministic MPS-to-CPU fallbacks: {result['log_audit']['deterministic_cpu_fallback_count']}")
    if result["issues"]:
        print("\nAUDIT ISSUES:")
        for issue in result["issues"]:
            print(" -", issue)
    else:
        print("\nExecution/artifact audit: PASS (no enabled model is missing its expected score artifact)")
    print("NOTE: a completed model is not a scientifically validated model; compare metrics on the same split and report uncertainty.")
    if args.output_json:
        output = Path(args.output_json).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print("JSON report:", output)
    return 1 if result["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

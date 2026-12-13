#!/usr/bin/env python3
"""Cross-check injected-timeline summary, window CSV and SQLite counters.

The SQLite database is opened read-only. This script does not rerun the
simulation or modify its artifacts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, UnicodeError):
        return None


def parse_bool(value: Any) -> bool | None:
    if value is True or str(value).strip().lower() in {"true", "1", "yes"}:
        return True
    if value is False or str(value).strip().lower() in {"false", "0", "no"}:
        return False
    return None


def metric_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def close(a: Any, b: Any, tol: float = 1e-8) -> bool:
    try:
        if a is None or b is None:
            return a is None and b is None
        return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    except (TypeError, ValueError):
        return False


def sqlite_run_counts(db_path: Path, run_id: str | None) -> dict[str, Any]:
    result: dict[str, Any] = {"database": str(db_path), "opened_read_only": False}
    if not db_path.is_file():
        result["warning"] = "simulation.sqlite not found"
        return result
    try:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=5.0) as conn:
            conn.row_factory = sqlite3.Row
            result["opened_read_only"] = True
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "runs" in tables:
                cols = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
                if run_id and {"run_id", "n_accepted"} <= cols:
                    row = conn.execute("SELECT n_accepted FROM runs WHERE run_id=?", (run_id,)).fetchone()
                    result["pipeline_run_n_accepted"] = int(row[0]) if row and row[0] is not None else None
            if "mitigation_results" in tables:
                cols = {row[1] for row in conn.execute("PRAGMA table_info(mitigation_results)")}
                if run_id and {"run_id", "accepted"} <= cols:
                    row = conn.execute(
                        "SELECT COUNT(*) AS n, COALESCE(SUM(CASE WHEN accepted=1 THEN 1 ELSE 0 END),0) AS accepted_n "
                        "FROM mitigation_results WHERE run_id=?", (run_id,),
                    ).fetchone()
                    result["mitigation_result_rows"] = int(row["n"])
                    result["mitigation_result_accepted_n"] = int(row["accepted_n"])
            result["tables_present"] = sorted(tables)
    except (sqlite3.Error, OSError, ValueError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def audit_simulation(artifact_dir: Path) -> dict[str, Any]:
    summary_path = artifact_dir / "summary.json"
    rows_path = artifact_dir / "pipeline_window_results.csv"
    summary = read_json(summary_path)
    issues: list[str] = []
    warnings: list[str] = []
    if summary is None:
        return {"status": "FAIL", "issues": [f"Missing or invalid {summary_path}"]}
    if not rows_path.is_file():
        return {"status": "FAIL", "issues": [f"Missing {rows_path}"]}

    rows: list[dict[str, Any]] = []
    try:
        with rows_path.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, UnicodeError, csv.Error) as exc:
        return {"status": "FAIL", "issues": [f"Could not read window CSV: {exc}"]}

    def row_flag(row: dict[str, Any]) -> bool | None:
        return parse_bool(row.get("anomaly_flag"))

    evaluable = [(r, row_flag(r)) for r in rows if row_flag(r) is not None]
    tp = sum(int(str(r.get("ground_truth_positive", "0")).strip() in {"1", "true", "True"}) == 1 and flag is True for r, flag in evaluable)
    fp = sum(str(r.get("ground_truth_positive", "0")).strip().lower() not in {"1", "true"} and flag is True for r, flag in evaluable)
    tn = sum(str(r.get("ground_truth_positive", "0")).strip().lower() not in {"1", "true"} and flag is False for r, flag in evaluable)
    fn = sum(str(r.get("ground_truth_positive", "0")).strip() in {"1", "true", "True"} and flag is False for r, flag in evaluable)
    precision = metric_ratio(tp, tp + fp)
    recall = metric_ratio(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and (precision + recall) > 0 else (0.0 if precision is not None and recall is not None else None)
    fpr = metric_ratio(fp, fp + tn)

    counts = summary.get("counts", {}) if isinstance(summary.get("counts"), dict) else {}
    metrics = summary.get("synthetic_detection_metrics", {}) if isinstance(summary.get("synthetic_detection_metrics"), dict) else {}
    if int(counts.get("windows_processed", -1)) != len(rows):
        issues.append(f"windows_processed mismatch: summary={counts.get('windows_processed')} CSV={len(rows)}")
    if int(metrics.get("n_evaluable_windows", -1)) != len(evaluable):
        issues.append(f"n_evaluable_windows mismatch: summary={metrics.get('n_evaluable_windows')} recomputed={len(evaluable)}")
    for key, computed in (("tp", tp), ("fp", fp), ("tn", tn), ("fn", fn)):
        if int(metrics.get(key, -1)) != computed:
            issues.append(f"{key} mismatch: summary={metrics.get(key)} recomputed={computed}")
    for key, computed in (("precision", precision), ("recall", recall), ("f1", f1), ("false_positive_rate", fpr)):
        if not close(metrics.get(key), computed):
            issues.append(f"{key} mismatch: summary={metrics.get(key)} recomputed={computed}")

    # Distinguish raw Pipeline/MitigationResult.accepted from the report's stricter
    # CF-verified accepted count. The latter requires CF evaluation and a non-NO_ACTION.
    action_values = [str(r.get("decision_action") or "NO_ACTION") for r in rows]
    proposed = sum(a != "NO_ACTION" for a in action_values)
    evaluated = sum(parse_bool(r.get("mitigation_evaluated")) is True for r in rows)
    verified = sum(parse_bool(r.get("mitigation_accepted")) is True for r in rows)
    raw_values = [parse_bool(r.get("mitigation_result_accepted")) for r in rows]
    raw_csv_count = sum(v is True for v in raw_values) if any(v is not None for v in raw_values) else None
    if int(counts.get("mitigation_evaluated_windows", -1)) != evaluated:
        issues.append(f"mitigation_evaluated_windows mismatch: summary={counts.get('mitigation_evaluated_windows')} CSV={evaluated}")
    if int(counts.get("mitigation_accepted_windows", -1)) != verified:
        issues.append(f"counterfactual-verified mitigation count mismatch: summary={counts.get('mitigation_accepted_windows')} CSV={verified}")
    raw_summary_count = counts.get("pipeline_mitigation_accepted_windows")
    if raw_summary_count is not None and raw_csv_count is not None and int(raw_summary_count) != raw_csv_count:
        issues.append(f"raw pipeline mitigation accepted count mismatch: summary={raw_summary_count} CSV={raw_csv_count}")

    db = sqlite_run_counts(artifact_dir / "simulation.sqlite", summary.get("run_id"))
    if db.get("pipeline_run_n_accepted") is not None and db.get("mitigation_result_accepted_n") is not None:
        if db["pipeline_run_n_accepted"] != db["mitigation_result_accepted_n"]:
            issues.append(
                "SQLite runs.n_accepted does not match accepted rows in mitigation_results: "
                f"{db['pipeline_run_n_accepted']} vs {db['mitigation_result_accepted_n']}"
            )
    if raw_summary_count is None and raw_csv_count is None and db.get("pipeline_run_n_accepted") is not None:
        warnings.append("Historical CSV predates mitigation_result_accepted column; used SQLite runs.n_accepted as the Pipeline raw-accepted counter.")

    source = summary.get("source_events")
    added = summary.get("injected_events")
    removed = summary.get("removed_baseline_events")
    arithmetic = None
    if all(isinstance(v, (int, float)) for v in (source, added, removed)):
        arithmetic = int(source) + int(added) - int(removed)

    result = {
        "schema_version": "temporal_sna_injected_simulation_audit_v1",
        "artifact_dir": str(artifact_dir.resolve()),
        "simulation_id": summary.get("simulation_id"),
        "run_id": summary.get("run_id"),
        "simulation_status": summary.get("status"),
        "rows_in_window_csv": len(rows),
        "detector_ready_windows": len(evaluable),
        "recomputed_detection_metrics": {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "false_positive_rate": fpr},
        "mitigation_accounting": {
            "decision_action_non_no_action_windows": proposed,
            "counterfactual_evaluated_windows_csv": evaluated,
            "counterfactual_verified_accepted_windows_csv": verified,
            "raw_pipeline_accepted_windows_csv": raw_csv_count,
            "raw_pipeline_accepted_windows_summary": raw_summary_count,
            "sqlite": db,
            "semantics": "Pipeline runs.n_accepted counts MitigationResult.accepted; this report's mitigation_accepted count is stricter and requires cf_evaluated=true, accepted=true, and a non-NO_ACTION decision. These are different measures, not interchangeable.",
        },
        "source_event_arithmetic": {"source_events": source, "injected_events": added, "removed_baseline_events": removed, "source_plus_added_minus_removed": arithmetic, "note": "This is whole prepared-stream arithmetic; max_windows may mean only a prefix of that stream is replayed."},
        "issues": issues,
        "warnings": warnings,
        "status": "PASS" if not issues else "FAIL",
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True, help="Injected simulation artifact directory")
    args = parser.parse_args()
    artifact_dir = Path(args.artifact_dir).resolve()
    if not artifact_dir.is_dir():
        print(f"ERROR: directory does not exist: {artifact_dir}", file=sys.stderr)
        return 2
    result = audit_simulation(artifact_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    output = artifact_dir / "audit_reconciliation.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Reconciliation report:", output)
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

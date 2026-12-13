#!/usr/bin/env python3
"""Audit event IDs, timestamps, ordering, duplicates and window occupancy in a CSV.

This is a pre-ingestion integrity diagnostic. It does not label anomalies and does not
change the input file. Exit 0 means the file was readable and has no invalid IDs/times
or conflicting duplicate IDs; exact duplicates and out-of-order arrivals are reported
as warnings in the JSON report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.streaming.quality_monitor import StreamQualityMonitor, timestamp_epoch

ALIASES = {
    "event_id": ("event_id", "eventId", "id", "event", "interaction_id"),
    "timestamp": ("timestamp", "time", "ts", "created_at", "datetime", "unix_time"),
    "source_node": ("source_node", "source", "src", "source_id", "user_id", "sender"),
    "target_node": ("target_node", "target", "dst", "target_id", "receiver", "recipient"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_column(columns, explicit: str | None, aliases: tuple[str, ...], *, required: bool) -> str | None:
    if explicit:
        if explicit not in columns:
            raise ValueError(f"Configured column {explicit!r} is not present. Columns: {list(columns)}")
        return explicit
    lowered = {str(c).lower(): str(c) for c in columns}
    for name in aliases:
        if name.lower() in lowered:
            return lowered[name.lower()]
    if required:
        raise ValueError(f"Could not detect a required column. Tried aliases: {aliases}; columns={list(columns)}")
    return None


def run_audit(args) -> dict:
    source = Path(args.input).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    frame = pd.read_csv(source)
    id_col = pick_column(frame.columns, args.event_id_column, ALIASES["event_id"], required=True)
    ts_col = pick_column(frame.columns, args.timestamp_column, ALIASES["timestamp"], required=True)
    source_col = pick_column(frame.columns, args.source_column, ALIASES["source_node"], required=False)
    target_col = pick_column(frame.columns, args.target_column, ALIASES["target_node"], required=False)
    if args.window_seconds < 1:
        raise ValueError("--window-seconds must be >= 1")

    monitor = StreamQualityMonitor(
        max_seen_event_ids=args.max_seen_event_ids,
        allowed_lateness_seconds=args.allowed_lateness_seconds,
        duplicate_policy=args.duplicate_policy,
        late_policy=args.late_policy,
        invalid_event_policy="drop",
    )
    per_window: dict[int, dict] = {}
    invalid_rows: list[dict] = []
    for row_index, row in frame.iterrows():
        event = {
            "event_id": row.get(id_col),
            "timestamp": row.get(ts_col),
            "source_node": row.get(source_col) if source_col else None,
            "target_node": row.get(target_col) if target_col else None,
        }
        accepted = monitor.observe(event)
        event_id_valid = pd.notna(row.get(id_col)) and bool(str(row.get(id_col)).strip())
        timestamp_valid = True
        try:
            epoch = timestamp_epoch(row.get(ts_col))
            window_id = int(epoch // args.window_seconds)
            bucket = per_window.setdefault(window_id, {"window_id": window_id, "window_start_epoch": window_id * args.window_seconds, "event_count": 0, "unique_sources": set(), "unique_targets": set()})
            bucket["event_count"] += 1
            if source_col and pd.notna(row.get(source_col)):
                bucket["unique_sources"].add(str(row.get(source_col)))
            if target_col and pd.notna(row.get(target_col)):
                bucket["unique_targets"].add(str(row.get(target_col)))
        except (ValueError, TypeError, OverflowError):
            timestamp_valid = False
        if not event_id_valid or not timestamp_valid:
            issues = []
            if not event_id_valid:
                issues.append("missing_event_id")
            if not timestamp_valid:
                issues.append("invalid_timestamp")
            invalid_rows.append({"row_index_0_based": int(row_index), "event_id": str(row.get(id_col)), "timestamp_raw": str(row.get(ts_col)), "issue": ";".join(issues)})

    stats = monitor.snapshot()
    conflict_count = stats["conflicting_duplicate_ids"]
    invalid_count = stats["invalid_events"]
    exact_duplicate_count = max(0, stats["duplicate_event_ids"] - conflict_count)
    if len(frame) == 0 or invalid_count or conflict_count:
        status = "FAIL"
    elif exact_duplicate_count or stats["out_of_order_events"] or stats["evicted_event_ids"]:
        status = "PASS_WITH_WARNINGS"
    else:
        status = "PASS"
    bucket_rows = []
    for key in sorted(per_window):
        row = per_window[key]
        row = dict(row)
        row["window_start_utc"] = pd.to_datetime(row.pop("window_start_epoch"), unit="s", utc=True).isoformat()
        row["unique_sources"] = len(row["unique_sources"])
        row["unique_targets"] = len(row["unique_targets"])
        bucket_rows.append(row)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(bucket_rows, columns=["window_id", "window_start_utc", "event_count", "unique_sources", "unique_targets"]).to_csv(output_dir / "stream_window_occupancy.csv", index=False)
    pd.DataFrame(invalid_rows, columns=["row_index_0_based", "event_id", "timestamp_raw", "issue"]).to_csv(output_dir / "stream_invalid_rows.csv", index=False)
    report = {
        "schema_version": "stream_input_integrity_audit_v1",
        "status": status,
        "scientific_claim": "input integrity and event-order diagnostics only; this does not establish anomaly detection effectiveness or native labels",
        "source_file": str(source),
        "source_sha256": sha256_file(source),
        "rows_read": int(len(frame)),
        "columns": {"event_id": id_col, "timestamp": ts_col, "source_node": source_col, "target_node": target_col},
        "window_seconds": int(args.window_seconds),
        "windows_observed": len(bucket_rows),
        "empty_windows_between_observed_windows_not_materialized": True,
        "quality": stats,
        "derived_counts": {
            "exact_duplicate_observations": exact_duplicate_count,
            "conflicting_duplicate_observations": conflict_count,
            "invalid_event_rows": invalid_count,
            "out_of_order_arrivals": stats["out_of_order_events"],
            "windows_with_events": len(bucket_rows),
        },
        "artifacts": {
            "report": str(output_dir / "stream_input_integrity_report.json"),
            "window_occupancy": str(output_dir / "stream_window_occupancy.csv"),
            "invalid_rows": str(output_dir / "stream_invalid_rows.csv"),
        },
        "limitations": [
            "A status of PASS or PASS_WITH_WARNINGS is not scientific validation.",
            "If event-ID cache evictions occur, duplicate detection was bounded and not globally complete.",
            "Window IDs are absolute epoch buckets; they do not automatically match the framework's dataset-relative window IDs.",
            "Only columns reported in the schema map were examined; provider-specific semantics still require source documentation.",
        ],
    }
    (output_dir / "stream_input_integrity_report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input event CSV; never modified")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--event-id-column")
    parser.add_argument("--timestamp-column")
    parser.add_argument("--source-column")
    parser.add_argument("--target-column")
    parser.add_argument("--window-seconds", type=int, default=3600)
    parser.add_argument("--max-seen-event-ids", type=int, default=100000)
    parser.add_argument("--allowed-lateness-seconds", type=float, default=0.0)
    parser.add_argument("--duplicate-policy", choices=("keep", "drop", "error"), default="keep")
    parser.add_argument("--late-policy", choices=("keep", "drop", "error"), default="keep")
    args = parser.parse_args(argv)
    try:
        report = run_audit(args)
    except Exception as exc:
        print(json.dumps({"status": "AUDIT_ERROR", "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return 2
    print(json.dumps({"status": report["status"], "rows_read": report["rows_read"], "quality": report["quality"], "artifacts": report["artifacts"]}, indent=2))
    return 1 if report["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run standalone topology-aware digital-twin forecast/what-if evaluation on CollegeMsg."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_events(dataset_path: str | Path):
    from app.ingestion.college_msg_adapter import CollegeMsgTemporalAdapter
    adapter = CollegeMsgTemporalAdapter({"file_path": str(Path(dataset_path).expanduser().resolve()), "name": "college_msg_public"})
    adapter.load()
    return list(adapter.iter_events()), adapter.stats()


def run(dataset_path: str | Path, output_dir: str | Path, *, window_seconds: int = 21600, max_windows: int | None = None, lookback: int = 4):
    from app.research.topology_digital_twin import run_topology_digital_twin
    events, source_stats = load_events(dataset_path)
    report = run_topology_digital_twin(events, output_dir, window_seconds=window_seconds, max_windows=max_windows, lookback=lookback)
    report["dataset_adapter_stats"] = source_stats
    out = Path(output_dir) / "topology_twin_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Topology digital twin: {report['status']}")
    print(f"Windows: {report.get('n_windows')} | selected model: {report.get('forecast_selection', {}).get('selected_model', 'not fitted')}")
    print(f"Report: {out}")
    if report.get("status") not in {"COMPLETE_REVIEW_REQUIRED", "SKIPPED_INSUFFICIENT_WINDOWS"}:
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-file", default="data/public/CollegeMsg.txt.gz")
    parser.add_argument("--output-dir", default="research_runs/topology_digital_twin_manual")
    parser.add_argument("--window-seconds", type=int, default=21600)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--lookback", type=int, default=4)
    args = parser.parse_args()
    try:
        return run(args.dataset_file, args.output_dir, window_seconds=args.window_seconds, max_windows=args.max_windows, lookback=args.lookback)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""
Full Higgs Baseline Runner
==========================
Runs the existing Pipeline on the complete temporal Higgs dataset
(563,069 interaction records).

Reads:  app/config/settings.yaml  (dataset.mode must be "full")
Writes: experiments/full_higgs_baseline/<UTC timestamp>/
            run.log
            windows.jsonl
            run_summary.json

This is a thin execution wrapper. It does NOT modify the pipeline,
detectors, risk, mitigation, or replay logic. It only iterates the
existing Pipeline.run() generator and records what happens.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# --- optional memory tracking (psutil if available, else no-op) ---
try:
    import psutil  # type: ignore
    _PROC = psutil.Process()
    def _rss_mb() -> float | None:
        try:
            return _PROC.memory_info().rss / (1024.0 * 1024.0)
        except Exception:
            return None
except Exception:
    def _rss_mb() -> float | None:
        return None

from app.pipeline import Pipeline


CONFIG_PATH = "app/config/settings.yaml"
OUT_ROOT = Path("experiments/full_higgs_baseline")
PROGRESS_EVERY = 50


def _load_config(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class Tee:
    """Write to stdout and to a log file simultaneously."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def main() -> int:
    t_start_wall = datetime.now(timezone.utc)
    t_start = time.perf_counter()

    cfg = _load_config(CONFIG_PATH)

    # --- hard safety checks ---
    mode = cfg["dataset"].get("mode")
    if mode != "full":
        print(f"ERROR: expected dataset.mode == 'full', got {mode!r}")
        print("Edit app/config/settings.yaml and change mode: sample -> full")
        return 2

    file_path = cfg["dataset"]["file_path"]
    if not Path(file_path).exists():
        print(f"ERROR: dataset file not found: {file_path}")
        return 2

    # --- output directory ---
    stamp = t_start_wall.strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    jsonl_path = out_dir / "windows.jsonl"
    summary_path = out_dir / "run_summary.json"

    log_file = open(log_path, "w", encoding="utf-8")
    orig_stdout = sys.stdout
    sys.stdout = Tee(orig_stdout, log_file)

    try:
        print("=" * 78)
        print("FULL HIGGS BASELINE — traditional pipeline execution")
        print("=" * 78)
        print(f"Started (UTC)     : {t_start_wall.isoformat()}")
        print(f"Dataset path      : {file_path}")
        print(f"Dataset mode      : {mode}")
        print(f"Window minutes    : {cfg['stream']['window_minutes']}")
        print(f"Replay speed      : {cfg['stream']['replay_speed']}")
        print(f"Storage path      : {cfg['storage']['path']}")
        print(f"Output directory  : {out_dir}")
        print(f"Initial RSS (MB)  : {_rss_mb()}")
        print()

        pipeline = Pipeline(cfg, persist=True)
        run_id = pipeline.init_storage()
        print(f"Run ID            : {run_id}")
        print()

        n_windows = 0
        n_events = 0
        first_ts = None
        last_ts = None
        peak_rss = _rss_mb()
        n_high_or_critical = 0
        n_mitigations_accepted = 0

        jsonl = open(jsonl_path, "w", encoding="utf-8")

        try:
            for result in pipeline.run(max_windows=None):
                n_windows += 1
                snap = result.snapshot
                ae = result.anomaly_event
                rk = result.risk
                mt = result.mitigation

                ev_count = int(getattr(snap, "event_count", 0) or 0)
                n_events += ev_count

                if first_ts is None:
                    first_ts = snap.start_time
                last_ts = snap.end_time

                if rk.risk_level in ("high", "critical"):
                    n_high_or_critical += 1
                if mt.accepted:
                    n_mitigations_accepted += 1

                row = {
                    "window_id": int(result.window_id),
                    "start_time": snap.start_time.isoformat(),
                    "end_time": snap.end_time.isoformat(),
                    "event_count": ev_count,
                    "nodes": int(result.sna.network.num_nodes),
                    "edges": int(result.sna.network.num_edges),
                    "density": float(result.sna.network.density),
                    "avg_degree": float(result.sna.network.avg_degree),
                    "clustering": float(result.sna.network.avg_clustering),
                    "modularity": float(result.sna.communities.modularity),
                    "num_communities": int(result.sna.communities.num_communities),
                    "anomaly_score": float(ae.score),
                    "anomaly_level": str(ae.level),
                    "risk_score": float(rk.risk_score),
                    "risk_level": str(rk.risk_level),
                    "action": str(mt.action),
                    "cf_evaluated": bool(mt.cf_evaluated),
                    "accepted": bool(mt.accepted),
                    "reduction": None if mt.reduction is None else float(mt.reduction),
                    "reduction_pct": None if mt.reduction_pct is None else float(mt.reduction_pct),
                    "intervention_cost": float(mt.intervention_cost),
                    "mitigation_score": None if mt.mitigation_score is None else float(mt.mitigation_score),
                }
                jsonl.write(json.dumps(row, default=str) + "\n")

                if n_windows % PROGRESS_EVERY == 0 or rk.risk_level in ("high", "critical"):
                    mem = _rss_mb()
                    if mem is not None and (peak_rss is None or mem > peak_rss):
                        peak_rss = mem
                    elapsed = time.perf_counter() - t_start
                    rss_str = "n/a" if mem is None else f"{mem:.1f}MB"
                    print(
                        f"[{elapsed:8.1f}s] W={result.window_id:5d}  "
                        f"events={n_events:7d}  n={result.sna.network.num_nodes:5d}  "
                        f"e={result.sna.network.num_edges:5d}  "
                        f"anom={ae.score:5.3f}  risk={rk.risk_level:8s}  "
                        f"act={mt.action:32s}  rss={rss_str}"
                    )

                if n_windows % PROGRESS_EVERY == 0:
                    jsonl.flush()
        finally:
            jsonl.close()

        t_end = time.perf_counter()
        t_end_wall = datetime.now(timezone.utc)
        runtime = t_end - t_start

        # --- DB row counts for this run ---
        con = sqlite3.connect(cfg["storage"]["path"])
        db_counts = {}
        for table in [
            "window_metrics", "feature_vectors", "anomaly_events",
            "risk_assessments", "action_decisions", "mitigation_results",
        ]:
            db_counts[table] = con.execute(
                f"SELECT COUNT(*) FROM {table} WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
        con.close()

        summary = {
            "run_id": run_id,
            "started_at_utc": t_start_wall.isoformat(),
            "finished_at_utc": t_end_wall.isoformat(),
            "runtime_seconds": runtime,
            "dataset_path": file_path,
            "dataset_mode": mode,
            "window_minutes": cfg["stream"]["window_minutes"],
            "n_windows": n_windows,
            "n_events_processed": n_events,
            "first_timestamp": first_ts.isoformat() if first_ts else None,
            "last_timestamp": last_ts.isoformat() if last_ts else None,
            "n_high_or_critical_windows": n_high_or_critical,
            "n_mitigations_accepted": n_mitigations_accepted,
            "peak_rss_mb": peak_rss,
            "db_counts": db_counts,
        }
        summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

        print()
        print("=" * 78)
        print("FULL HIGGS BASELINE — COMPLETE")
        print("=" * 78)
        print(f"Run ID            : {run_id}")
        print(f"Events processed  : {n_events}")
        print(f"Windows processed : {n_windows}")
        print(f"First timestamp   : {first_ts}")
        print(f"Last timestamp    : {last_ts}")
        print(f"Runtime           : {runtime:.1f}s")
        print(f"Peak RSS (MB)     : {peak_rss}")
        print(f"High/critical     : {n_high_or_critical}")
        print(f"Mitig. accepted   : {n_mitigations_accepted}")
        print()
        print("DB row counts for this run:")
        for k, v in db_counts.items():
            print(f"  {k:24s} {v}")
        print()
        print(f"Summary written   : {summary_path}")
        print(f"Windows JSONL     : {jsonl_path}")
        print(f"Log               : {log_path}")
        return 0

    except Exception:
        print()
        print("=" * 78)
        print("FULL HIGGS BASELINE — FAILED")
        print("=" * 78)
        traceback.print_exc()
        return 1
    finally:
        sys.stdout = orig_stdout
        log_file.close()


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""Run the production traditional SNA pipeline on a deterministic injected timeline."""
from __future__ import annotations
import argparse, copy, logging, sys, uuid
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pipeline import Pipeline
from app.research.injected_timeline_simulation import (
    InMemoryEventAdapter, finalize_injected_simulation, prepare_injected_simulation,
    prediction_row,
)


def deep_merge(base, overlay):
    if not isinstance(base, dict) or not isinstance(overlay, dict):
        return copy.deepcopy(overlay)
    out=copy.deepcopy(base)
    for key,value in overlay.items():
        if key in out and isinstance(out[key],dict) and isinstance(value,dict):
            out[key]=deep_merge(out[key],value)
        else:
            out[key]=copy.deepcopy(value)
    return out


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="app/config/settings.yaml", help="Production-style pipeline settings YAML")
    parser.add_argument("--overlay", action="append", default=[], help="Optional YAML overlay; repeatable")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--severity", choices=["low","medium","high"], default="medium")
    parser.add_argument("--max-events", type=int, default=150000)
    parser.add_argument("--max-windows", type=int, default=160)
    parser.add_argument("--preserve-volume", action="store_true", help="Use volume-preserving variants where supported")
    parser.add_argument("--families", default="all", help="all or comma-separated names from the six supported families")
    parser.add_argument("--log-level", default="INFO")
    args=parser.parse_args()
    logging.basicConfig(level=getattr(logging,args.log_level.upper(),logging.INFO),format="%(asctime)s | %(levelname)s | %(message)s")
    root=Path.cwd().resolve()
    config_path=Path(args.config)
    if not config_path.is_absolute(): config_path=(root/config_path).resolve()
    if not config_path.is_file():
        print(f"ERROR: config does not exist: {config_path}",file=sys.stderr); return 2
    config=yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    for overlay in args.overlay:
        p=Path(overlay)
        if not p.is_absolute(): p=(root/p).resolve()
        if not p.is_file():
            print(f"ERROR: overlay does not exist: {p}",file=sys.stderr); return 2
        config=deep_merge(config,yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    families=None if args.families.strip().lower()=="all" else [x.strip().upper() for x in args.families.split(",") if x.strip()]
    simulation_id=uuid.uuid4().hex
    prepared=None
    rows=[]
    run_id=None
    try:
        prepared=prepare_injected_simulation(
            config,project_root=root,simulation_id=simulation_id,seed=args.seed,
            severity=args.severity,preserve_volume=args.preserve_volume,
            max_events=args.max_events,max_windows=args.max_windows,families=families,
        )
        print(f"Simulation ID: {simulation_id}")
        print(f"Source events: {len(prepared.events)} after injection; source dataset stats: {prepared.dataset_stats}")
        print(f"Windows available/capped: {prepared.estimated_windows}/{prepared.max_windows}")
        print(f"Families: {', '.join(rec['anomaly_type'] for rec in prepared.records)}")
        pipeline=Pipeline(prepared.config,persist=True)
        pipeline.adapter=InMemoryEventAdapter(prepared.events,prepared.dataset_stats)
        run_id=pipeline.init_storage()
        for result in pipeline.run(max_windows=prepared.max_windows):
            truth=prepared.ground_truth_by_window.get(int(result.window_id),{"positive":0,"anomaly_types":[],"injection_ids":[]})
            rows.append(prediction_row(result,truth,run_id))
            types=",".join(truth.get("anomaly_types",[])) or "clean"
            decision=getattr(getattr(result,"decision",None),"action",None)
            risk=getattr(getattr(result,"risk",None),"risk_level",None)
            print(f"window={result.window_id:04d} events={getattr(result.snapshot,'event_count',0)} injected={types} risk={risk} action={decision}")
        summary=finalize_injected_simulation(prepared,status="COMPLETED",run_id=run_id,prediction_rows=rows)
        print("\nINJECTED TIMELINE SIMULATION: PASS")
        print(f"Artifacts: {prepared.artifact_dir}")
        print(f"SQLite: {prepared.artifact_dir/'simulation.sqlite'}")
        print(f"Report: {prepared.artifact_dir/'report.md'}")
        print(f"Windows processed: {len(rows)}")
        print(f"Detector flagged windows: {summary['counts']['detector_flagged_windows']}")
        print(f"Ground-truth positive windows processed: {summary['counts']['ground_truth_positive_windows_processed']}")
        print("Scientific status: synthetic_demo_not_scientific_validation")
        return 0
    except Exception as exc:
        logging.getLogger(__name__).exception("Injected timeline simulation failed")
        if prepared is not None:
            try:
                finalize_injected_simulation(prepared,status="FAILED",run_id=run_id,prediction_rows=rows,error=f"{type(exc).__name__}: {exc}")
            except Exception:
                logging.getLogger(__name__).exception("Could not write final failure summary")
        return 1

if __name__=="__main__": raise SystemExit(main())

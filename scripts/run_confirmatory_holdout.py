#!/usr/bin/env python3
"""Run a frozen holdout exactly once; failed attempts still consume the lock."""
from __future__ import annotations
import argparse, json, os, sys, traceback
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
from app.research.confirmatory_holdout import sha256_file, atomic_json, verify_lock

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument("--lock",required=True); ap.add_argument("--config",default="app/config/research.yaml"); ap.add_argument("--overlay",action="append",default=[])
 ap.add_argument("--dataset-file",required=True); ap.add_argument("--output-root",default="research_runs/confirmatory_consumed")
 ap.add_argument("--dry-run",action="store_true"); a=ap.parse_args()
 lock_path=Path(a.lock).resolve()
 lock=json.loads(lock_path.read_text(encoding="utf-8"))
 effective=verify_lock(ROOT,lock,a.config,a.overlay,a.dataset_file,a.output_root)
 run_id="confirmatory_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
 output_root=Path(a.output_root).resolve(); run_dir=output_root/run_id
 if run_dir.exists(): raise FileExistsError(f"Would overwrite existing result directory: {run_dir}")
 if a.dry_run:
  print(json.dumps({"status":"DRY_RUN_PASS","lock":str(lock_path),"dataset_sha256":lock["dataset"]["sha256"],"protocol_sha256":lock["effective_protocol_sha256"],"run_dir":str(run_dir),"roster":lock["enabled_model_roster"],"lock_would_be_consumed":False},indent=2)); return 0
 # A permanent claim marker handles concurrent attempts. If execution crashes, the
 # marker is intentionally retained and the lock cannot be reused.
 claim=lock_path.with_suffix(lock_path.suffix+".consumed.claim")
 fd=os.open(str(claim),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
 with os.fdopen(fd,"w",encoding="utf-8") as f:
  json.dump({"claimed_at":datetime.now(timezone.utc).isoformat(),"pid":os.getpid()},f); f.write("\n"); f.flush(); os.fsync(f.fileno())
 lock["status"]="CONSUMED_STARTED"; lock.setdefault("consumption",{}).update({"started_at":datetime.now(timezone.utc).isoformat(),"run_dir":str(run_dir),"failure":None})
 atomic_json(lock_path,lock)
 try:
  # Adapter registration for the CollegeMsg path is explicit and only used when named.
  adapter=lock["dataset"]["adapter"]
  if adapter=="college_msg_public":
   import app.ingestion
   from app.ingestion.college_msg_adapter import CollegeMsgTemporalAdapter
   app.ingestion.ADAPTER_REGISTRY["college_msg_public"]=CollegeMsgTemporalAdapter
  effective.setdefault("run",{})["artifact_root"]=str(output_root)
  effective["run"]["run_id"]=run_id
  effective["dataset"]["file_path"]=str(Path(a.dataset_file).expanduser().resolve())
  from app.research.orchestrator import ResearchOrchestrator
  summary=ResearchOrchestrator(effective).run()
  summary_file=run_dir/"summary.json"
  if not summary_file.is_file(): raise RuntimeError("ResearchOrchestrator returned without writing summary.json")
  lock["status"]="CONSUMED_COMPLETE"
  lock["consumption"].update({"finished_at":datetime.now(timezone.utc).isoformat(),"run_dir":str(run_dir),"summary_sha256":sha256_file(summary_file),"execution_status":summary.get("execution_status"),"research_status":summary.get("status")})
  atomic_json(lock_path,lock)
  print(json.dumps({"status":lock["status"],"run_dir":str(run_dir),"summary_sha256":lock["consumption"]["summary_sha256"],"research_status":summary.get("status"),"note":"Holdout lock is consumed and cannot be reused, including after a completed run."},indent=2))
  return 0
 except Exception as exc:
  lock["status"]="CONSUMED_FAILED_DO_NOT_REUSE"
  lock["consumption"].update({"finished_at":datetime.now(timezone.utc).isoformat(),"failure":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc(limit=20)})
  atomic_json(lock_path,lock)
  raise
if __name__=="__main__": raise SystemExit(main())

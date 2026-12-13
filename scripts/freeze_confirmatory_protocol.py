#!/usr/bin/env python3
"""Freeze a one-shot model/evaluation protocol and data-file identity."""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
from app.research.confirmatory_holdout import build_lock, atomic_json

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument("--config",default="app/config/research.yaml"); ap.add_argument("--overlay",action="append",default=[])
 ap.add_argument("--dataset-file",required=True); ap.add_argument("--adapter",default=None)
 ap.add_argument("--output",default="research_runs/confirmatory/holdout_lock.json")
 ap.add_argument("--confirm-unseen-holdout",action="store_true",help="attest that this evaluation source/partition is genuinely untouched and protocol is now frozen")
 a=ap.parse_args()
 if not a.confirm_unseen_holdout: ap.error("Refusing to freeze without --confirm-unseen-holdout; do not attest if this test/data outcome has already been inspected")
 target=Path(a.output).resolve()
 if target.exists(): raise FileExistsError(f"Refusing to overwrite an existing holdout lock: {target}")
 lock=build_lock(ROOT,a.config,a.overlay,a.dataset_file,a.adapter or "",True)
 # Atomic O_EXCL destination prevents accidental replacement of an existing lock.
 target.parent.mkdir(parents=True,exist_ok=True)
 fd=os.open(str(target),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
 try:
  with os.fdopen(fd,"w",encoding="utf-8") as f:
   import json; json.dump(lock,f,indent=2,sort_keys=True,allow_nan=False); f.write("\n"); f.flush(); os.fsync(f.fileno())
 except Exception:
  target.unlink(missing_ok=True); raise
 print(f"FROZEN one-shot protocol: {target}")
 print(f"Data SHA-256: {lock['dataset']['sha256']}")
 print(f"Effective protocol SHA-256: {lock['effective_protocol_sha256']}")
 print(f"Enabled model roster ({len(lock['enabled_model_roster'])}): {', '.join(lock['enabled_model_roster'])}")
 print("NOTE: a hash cannot prove non-inspection; the attestation is the operator's responsibility.")
if __name__=="__main__": main()

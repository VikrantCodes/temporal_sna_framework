#!/usr/bin/env python3
"""Aggregate execution artifacts without upgrading missing scientific evidence to PASS."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pandas as pd

def load_json(p):
 try: return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
 except Exception as e: return {"status":"unreadable","error":str(e)}

def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--run-dir",required=True); ap.add_argument("--output",default=None); a=ap.parse_args()
 d=Path(a.run_dir).resolve(); checks={}
 checks["summary_exists"]=(d/"summary.json").is_file(); checks["model_window_predictions_exists"]=(d/"evaluation/model_window_predictions.csv").is_file(); checks["stream_metrics_exist"]=(d/"representation/streaming_metrics.json").is_file()
 summary=load_json(d/"summary.json") or {}; phase=summary.get("remaining_phases",{}) or {}
 checks["twin_phase"]={"status":(phase.get("ai_twin") or {}).get("status"),"test_status":(phase.get("ai_twin") or {}).get("test_evaluation_status"),"skill_ci":(phase.get("ai_twin") or {}).get("selected_test_skill_moving_block_bootstrap_ci")}
 checks["agentic_phase"]={"status":(phase.get("agentic") or {}).get("status"),"inference_trace":(phase.get("agentic") or {}).get("inference_trace")}
 checks["mitigation_comparison_phase"]={"status":(phase.get("mitigation_comparison") or {}).get("status"),"enabled":(phase.get("mitigation_comparison") or {}).get("enabled")}
 predp=d/"evaluation/model_window_predictions.csv"
 if predp.exists():
  frame=pd.read_csv(predp); checks["prediction_export"]={"rows":len(frame),"models":sorted(frame.model.dropna().astype(str).unique().tolist()),"labeled_rows":int(pd.to_numeric(frame.label,errors="coerce").isin([0,1]).sum()),"distinct_temporal_roles":sorted(frame.temporal_role.dropna().astype(str).unique().tolist()) if "temporal_role" in frame else []}
 checks["scientific_gates"]={
  "independent_risk_impact_labels":"BLOCKED_PENDING_INDEPENDENT_LABELS",
  "native_temporal_anomaly_labels":"BLOCKED_COLLEGEMSG_HAS_NO_NATIVE_ANOMALY_LABELS",
  "cross_dataset_generalization":"BLOCKED_UNTIL_INDEPENDENT_TARGET_AND_LABELS",
  "representation_parity":"BLOCKED_UNTIL_MATCHED_CLEAN_FEATURE_TABLES_AND_PROVENANCE",
  "observed_mitigation_effectiveness":"BLOCKED_SIMULATION_HAS_NO_OBSERVED_OUTCOMES",
  "browser_manual_acceptance":"PENDING_HUMAN_CHECKLIST",
  "one_shot_confirmatory_holdout":"NOT_COMPLETE_UNLESS_SEPARATE_LOCK_AND_CONSUMPTION_ARTIFACTS_EXIST",
 }
 lock_candidates=list(d.glob("**/holdout_lock.json"))
 if lock_candidates: checks["holdout_locks"]=[{"path":str(x.relative_to(d)),"status":load_json(x).get("status") if isinstance(load_json(x),dict) else None} for x in lock_candidates]
 checks["overall_interpretation"]="Execution artifact audit only. PASS indicates expected artifacts exist, not that scientific gates pass. No empirical results are invented or thresholds retuned."
 out=Path(a.output).resolve() if a.output else d/"integrated_execution_audit.json"; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(checks,indent=2,allow_nan=False,default=str)+"\n",encoding="utf-8")
 print(json.dumps({"output":str(out),"prediction_export_exists":checks["model_window_predictions_exists"],"scientific_gates":checks["scientific_gates"]},indent=2))
if __name__=="__main__": main()

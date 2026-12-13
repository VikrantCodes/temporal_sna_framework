#!/usr/bin/env python3
"""Calibration-style audit of the traditional rule-based risk proxy vs synthetic labels.

This intentionally labels outputs `synthetic anomaly-window proxy`, not independent
impact-risk calibration. Independent impact labels are required for that claim.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from app.research.integrated_quality import expected_calibration_error

RISK="traditional_rule_based_risk_score"

def summarize(frame, label):
 if RISK not in frame or "label" not in frame: return {"status":"blocked_missing_risk_or_label_column","dataset_role":label}
 frame=frame.copy(); frame["risk_num"]=pd.to_numeric(frame[RISK],errors="coerce"); frame["label_num"]=pd.to_numeric(frame["label"],errors="coerce")
 out={"dataset_role":label,"interpretation":"descriptive synthetic anomaly-window proxy only; traditional risk score is derived from anomaly magnitude/persistence/features, not independent impact labels","by_split":{}}
 for split,g in frame.groupby("split",dropna=False):
  valid=g["risk_num"].between(0,1)&g["label_num"].isin([0,1])
  proxy=expected_calibration_error(g.loc[valid,"label_num"].to_numpy(),g.loc[valid,"risk_num"].to_numpy(),n_bins=10)
  proxy["status"]="descriptive_proxy_not_probability_calibration" if proxy.get("n",0) else proxy.get("status")
  proxy["positive_mean_risk"] = float(g.loc[valid & g["label_num"].eq(1),"risk_num"].mean()) if (valid & g["label_num"].eq(1)).any() else None
  proxy["negative_mean_risk"] = float(g.loc[valid & g["label_num"].eq(0),"risk_num"].mean()) if (valid & g["label_num"].eq(0)).any() else None
  proxy["positive_count"] = int((valid & g["label_num"].eq(1)).sum()); proxy["negative_count"] = int((valid & g["label_num"].eq(0)).sum())
  out["by_split"][str(split)]=proxy
 return out

def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--injected",required=True); ap.add_argument("--clean"); ap.add_argument("--output-dir",required=True); a=ap.parse_args()
 inj_path=Path(a.injected); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
 injected=pd.read_csv(inj_path); report={"status":"complete_descriptive","injected":summarize(injected,"synthetic_injected_or_supplied_labelled_run"),"paired_clean_injected":None,"independent_risk_labels_available":False,"native_temporal_anomaly_labels_available":False}
 if a.clean:
  clean_path=Path(a.clean); clean=pd.read_csv(clean_path)
  # Score appears once per model/window, whereas the risk proxy is shared across models.
  def base(x):
   keys=[c for c in ("seed","window_id") if c in x]
   if not keys: raise ValueError("Need seed and window_id columns to pair runs")
   z=x[keys+[RISK]].copy(); z[RISK]=pd.to_numeric(z[RISK],errors="coerce"); return z.groupby(keys,dropna=False)[RISK].mean().reset_index()
  m=base(injected).merge(base(clean),on=[c for c in ("seed","window_id") if c in injected and c in clean],how="inner",suffixes=("_injected","_clean"))
  m["risk_delta_injected_minus_clean"]=m[f"{RISK}_injected"]-m[f"{RISK}_clean"]
  m.to_csv(out/"paired_risk_proxy_deltas.csv",index=False)
  delta=pd.to_numeric(m["risk_delta_injected_minus_clean"],errors="coerce").dropna()
  report["paired_clean_injected"]={"status":"complete" if len(delta) else "blocked_no_matched_finite_pairs","pairs":int(len(delta)),"mean_delta":float(delta.mean()) if len(delta) else None,"median_delta":float(delta.median()) if len(delta) else None,"positive_delta_fraction":float((delta>0).mean()) if len(delta) else None,"matched_keys":[c for c in ("seed","window_id") if c in injected and c in clean],"warning":"separate clean and injected runs are pairable only if seed/window identities and source protocol genuinely match"}
 report["scientific_gate"]={"independent_risk_impact_calibration":"BLOCKED_NO_INDEPENDENT_IMPACT_LABELS","synthetic_risk_proxy_audit":"DESCRIPTIVE_ONLY","thresholds_changed":False}
 (out/"risk_proxy_calibration_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False,default=str)+"\n",encoding="utf-8")
 print(json.dumps({"status":report["status"],"scientific_gate":report["scientific_gate"],"output":str(out/"risk_proxy_calibration_audit.json")},indent=2))
if __name__=="__main__": main()

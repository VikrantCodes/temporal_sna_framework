#!/usr/bin/env python3
"""Diagnose false alarms by split and temporal role without retuning thresholds."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

ROLES = ["stable_clean", "recovery_only", "active_with_prior_recovery", "active_anomaly", "unknown"]

def calculate(frame: pd.DataFrame):
    required={"model","split","label","alert","temporal_role"}
    missing=required-set(frame.columns)
    if missing: raise ValueError(f"Prediction table missing columns: {sorted(missing)}")
    frame=frame.copy()
    frame["label_num"]=pd.to_numeric(frame["label"],errors="coerce")
    frame["alert_num"]=pd.to_numeric(frame["alert"],errors="coerce")
    rows=[]
    for (model,split), group in frame.groupby(["model","split"],dropna=False):
        lab=group["label_num"]; alert=group["alert_num"]
        neg=lab.eq(0)&alert.notna(); pos=lab.eq(1)&alert.notna()
        fp=int((neg & alert.eq(1)).sum()); tn=int((neg & alert.eq(0)).sum())
        tp=int((pos & alert.eq(1)).sum()); fn=int((pos & alert.eq(0)).sum())
        rows.append({"model":str(model),"split":str(split),"n_scored":int(alert.notna().sum()),"n_labeled":int((lab.isin([0,1])&alert.notna()).sum()),"positives":int(pos.sum()),"negatives":int(neg.sum()),"false_alarms":fp,"true_negatives":tn,"true_positives":tp,"false_negatives":fn,"fpr":float(fp/(fp+tn)) if fp+tn else None,"alert_rate":float((alert.dropna()==1).mean()) if alert.notna().any() else None,"median_score":float(pd.to_numeric(group["score"],errors="coerce").median()) if "score" in group else None,"threshold_sources":";".join(sorted(set(group["threshold_source"].dropna().astype(str)))) if "threshold_source" in group else None,"test_threshold_retuned":False})
        for role in ROLES:
            sub=group[group["temporal_role"].fillna("unknown").astype(str).eq(role)]
            l=sub["label_num"]; a=sub["alert_num"]; negative=l.eq(0)&a.notna()
            fp_role=int((negative&a.eq(1)).sum()); tn_role=int((negative&a.eq(0)).sum())
            rows.append({"model":str(model),"split":str(split),"temporal_role_subgroup":role,"n_scored":int(a.notna().sum()),"n_labeled":int((l.isin([0,1])&a.notna()).sum()),"positives":int((l.eq(1)&a.notna()).sum()),"negatives":int(negative.sum()),"false_alarms":fp_role,"true_negatives":tn_role,"true_positives":int((l.eq(1)&a.eq(1)).sum()),"false_negatives":int((l.eq(1)&a.eq(0)).sum()),"fpr":float(fp_role/(fp_role+tn_role)) if fp_role+tn_role else None,"alert_rate":float((a.dropna()==1).mean()) if a.notna().any() else None,"median_score":float(pd.to_numeric(sub["score"],errors="coerce").median()) if "score" in sub else None,"threshold_sources":";".join(sorted(set(sub["threshold_source"].dropna().astype(str)))) if "threshold_source" in sub else None,"test_threshold_retuned":False})
    return pd.DataFrame(rows)

def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--predictions",required=True); ap.add_argument("--output-dir",required=True); ap.add_argument("--suspect-fpr",type=float,default=.20); args=ap.parse_args()
 source=Path(args.predictions); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
 df=pd.read_csv(source); report=calculate(df); csv=out/"detector_false_alarm_by_role.csv"; report.to_csv(csv,index=False)
 overall=[]
 for r in report.to_dict(orient="records"):
  if not r.get("temporal_role_subgroup"):
   overall.append(r)
 flagged=[r for r in overall if r.get("split")=="test" and r.get("fpr") is not None and r["fpr"]>args.suspect_fpr]
 payload={"status":"complete_descriptive_diagnostic","source_predictions":str(source.resolve()),"rows":len(df),"models":sorted(df["model"].dropna().astype(str).unique().tolist()),"thresholds_changed":False,"test_models_above_suspect_fpr":flagged,"likely_diagnostic_axes":["separate native traditional rule alarms from score-threshold alarms","stable-clean versus recovery-only versus active-overlap windows","validation versus test threshold transport","score distribution drift and score orientation","family-specific errors, warm-up/empty-window behavior"],"limitations":["If labels are synthetic injection labels, FPR is relative to that synthetic protocol, not native social abuse labels.","This script diagnoses only; it never changes/reselects thresholds.","Rule-based risk score is not independent impact-risk ground truth."],"table":str(csv)}
 (out/"detector_false_alarm_root_cause.json").write_text(json.dumps(payload,indent=2,allow_nan=False,default=str)+"\n",encoding="utf-8")
 print(json.dumps({"status":payload["status"],"table":str(csv),"test_models_above_suspect_fpr":[{"model":r["model"],"fpr":r["fpr"]} for r in flagged]},indent=2))
if __name__=="__main__": main()

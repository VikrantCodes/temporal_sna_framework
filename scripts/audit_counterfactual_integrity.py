#!/usr/bin/env python3
"""Recompute raw vs strict counterfactual counts from research CSV artifacts."""
from __future__ import annotations
import argparse, json, ast
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pandas as pd
from app.research.integrated_quality import strict_counterfactual_status, counterfactual_summary

def mapping(v):
 if isinstance(v,dict): return v
 if v is None or (isinstance(v,float) and pd.isna(v)): return {}
 try:
  x=json.loads(str(v)); return x if isinstance(x,dict) else {}
 except Exception:
  try:
   x=ast.literal_eval(str(v)); return x if isinstance(x,dict) else {}
  except Exception: return {}

def has_value(v):
 if v is None: return False
 try:
  import math
  if isinstance(v,(float,int)) and math.isnan(float(v)): return False
 except Exception: pass
 return True

def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--input",required=True); ap.add_argument("--output-dir",required=True); ap.add_argument("--minimum-score",type=float,default=.05); a=ap.parse_args()
 src=Path(a.input); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); df=pd.read_csv(src)
 records=[]
 for i,row in enumerate(df.to_dict(orient="records")):
  nested=mapping(row.get("counterfactual"))
  # For nested agentic decisions, keep actual action from the serialized decision.
  decision=mapping(row.get("decision"))
  merged={**nested,**{k:v for k,v in row.items() if k not in {"counterfactual","decision"} and has_value(v)}}
  if decision.get("action") and not merged.get("action"): merged["action"]=decision.get("action")
  status=strict_counterfactual_status(merged,minimum_score=a.minimum_score)
  status.update({"row_index":i,"window_id":row.get("window_id"),"policy":row.get("policy"),"approach":row.get("approach")})
  records.append(status)
 detail=out/"counterfactual_integrity_detail.csv"; pd.DataFrame(records).to_csv(detail,index=False)
 source_rows=[]
 for row in df.to_dict(orient="records"):
  source_rows.append({**mapping(row.get("counterfactual")), **{k:v for k,v in row.items() if k not in {"counterfactual","decision"} and has_value(v)}})
 summary=counterfactual_summary(source_rows,minimum_score=a.minimum_score)
 summary={"input":str(src.resolve()),**summary,"warning":"raw accepted and strict verified acceptance are different estimands; strict acceptance is not evidence of real-world impact reduction"}
 (out/"counterfactual_integrity_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False,default=str)+"\n",encoding="utf-8")
 print(json.dumps({k:summary.get(k) for k in ("n_decisions","raw_accepted_count","counterfactual_evaluated_count","strict_verified_accept_count","accepted_without_counterfactual_count")},indent=2))
if __name__=="__main__": main()

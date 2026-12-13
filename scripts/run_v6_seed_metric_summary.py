#!/usr/bin/env python3
"""Aggregate model metrics across independent seeds as mean/SD, not across windows."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from app.research.v6_completion_audit import aggregate_seed_metrics

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--input',required=True,help='CSV with model, seed, metric, value; optional condition')
 ap.add_argument('--output-dir',required=True)
 ap.add_argument('--group-columns',default='model,metric,condition')
 ap.add_argument('--seed-column',default='seed'); ap.add_argument('--value-column',default='value')
 a=ap.parse_args(); src=Path(a.input); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
 df=pd.read_csv(src); groups=[x.strip() for x in a.group_columns.split(',') if x.strip() and x.strip() in df.columns]
 if not groups: groups=[c for c in ('model','metric','condition') if c in df.columns]
 if a.seed_column not in df or a.value_column not in df: raise SystemExit(f'Input needs {a.seed_column!r} and {a.value_column!r}')
 result=aggregate_seed_metrics(df,group_columns=groups,seed_column=a.seed_column,value_column=a.value_column)
 result.to_csv(out/'seed_metric_mean_sd.csv',index=False)
 summary={'status':'complete' if len(result) else 'empty_after_validation','input':str(src.resolve()),'groups':groups,'seed_column':a.seed_column,'value_column':a.value_column,'rows':len(result),'aggregation_semantics':'first average repeated rows within each seed/group, then compute across-seed mean and sample SD; seeds not windows are replicates'}
 (out/'seed_metric_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8'); print(json.dumps(summary,indent=2)); return 0 if len(result) else 2
if __name__=='__main__': raise SystemExit(main())

#!/usr/bin/env python3
"""Audit paired volume-preserving vs volume-changing runs on matched seeds/scenarios."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import pandas as pd
from app.research.v6_completion_audit import paired_condition_differences


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metrics',required=True,help='CSV with one row per matched model/seed/scenario/condition/metric')
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--pair-columns',default='model,seed,scenario,metric')
    ap.add_argument('--condition-column',default='volume_condition')
    ap.add_argument('--value-column',default='value')
    ap.add_argument('--control-condition',default='volume_changing')
    ap.add_argument('--comparison-condition',default='volume_preserving')
    a=ap.parse_args(); src=Path(a.metrics); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(src)
    report=paired_condition_differences(df,pair_columns=[x.strip() for x in a.pair_columns.split(',') if x.strip()],condition_column=a.condition_column,value_column=a.value_column,control_condition=a.control_condition,comparison_condition=a.comparison_condition)
    report.to_csv(out/'paired_volume_condition_differences.csv',index=False)
    complete=report[report['pair_complete']]
    summary={'status':'complete' if len(complete) else 'blocked_no_complete_pairs','source':str(src.resolve()),'input_rows':len(df),'matched_pairs':len(complete),'unmatched_pairs':int((~report['pair_complete']).sum()),'mean_paired_difference':float(complete['paired_difference_comparison_minus_control'].mean()) if len(complete) else None,'sd_paired_difference':float(complete['paired_difference_comparison_minus_control'].std(ddof=1)) if len(complete)>1 else (0.0 if len(complete)==1 else None),'semantics':'paired across-seed/scenario difference; compare only after verifying matched injection budgets and protocol configuration'}
    (out/'paired_volume_condition_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2)); return 0 if summary['status']=='complete' else 2
if __name__=='__main__': raise SystemExit(main())

#!/usr/bin/env python3
"""Export FPR/recall breakdowns and across-seed mean/SD without retuning."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import pandas as pd
from app.research.v6_completion_audit import prediction_error_table, aggregate_seed_metrics


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions', required=True, help='model_window_predictions.csv path or run/suite directory (recursively loads per-seed CSV files)')
    ap.add_argument('--output-dir', required=True)
    a=ap.parse_args(); source=Path(a.predictions); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    if source.is_dir():
        files=sorted(source.rglob('model_window_predictions.csv'))
        if not files: raise SystemExit(f'No model_window_predictions.csv found under {source}')
        frames=[]
        for path in files:
            frame=pd.read_csv(path)
            if 'seed' not in frame.columns:
                import re
                match=re.search(r'seed_(\d+)', str(path))
                if match: frame['seed']=int(match.group(1))
            frame['source_artifact']=str(path)
            frames.append(frame)
        df=pd.concat(frames,ignore_index=True,sort=False)
    else:
        df=pd.read_csv(source)
    report=prediction_error_table(df)
    report.to_csv(out/'detector_fpr_recall_by_model_seed_split_role.csv',index=False)
    # Family recall is meaningful on windows with observed supplied positive labels.
    family_rows=[]
    if 'anomaly_types' in df.columns:
        d=df.copy(); d['label']=pd.to_numeric(d['label'],errors='coerce'); d['alert']=pd.to_numeric(d['alert'],errors='coerce')
        positives=d[d['label'].eq(1)&d['alert'].isin([0,1])]
        for row in positives.to_dict(orient='records'):
            fams=[x.strip() for x in str(row.get('anomaly_types') or 'UNKNOWN').split(';') if x.strip()] or ['UNKNOWN']
            for fam in fams: family_rows.append({**row,'active_anomaly_family':fam})
    if family_rows:
        ff=pd.DataFrame(family_rows); keys=[x for x in ('model','seed','split','active_anomaly_family') if x in ff.columns]
        rows=[]
        for key,g in ff.groupby(keys,dropna=False):
            key=key if isinstance(key,tuple) else (key,); item=dict(zip(keys,key)); y=g['label'].astype(int); p=g['alert'].astype(int)
            tp=int(((y==1)&(p==1)).sum()); fn=int(((y==1)&(p==0)).sum())
            item.update({'positive_labeled_rows':len(g),'tp':tp,'fn':fn,'recall':tp/(tp+fn) if tp+fn else None,
                         'claim_scope':'recall on synthetic or supplied active-anomaly labels; not native abuse prevalence'})
            rows.append(item)
        pd.DataFrame(rows).to_csv(out/'detector_recall_by_active_anomaly_family.csv',index=False)
    else:
        pd.DataFrame(columns=['model','seed','split','active_anomaly_family','positive_labeled_rows','tp','fn','recall']).to_csv(out/'detector_recall_by_active_anomaly_family.csv',index=False)
    seed_rows=[]
    if 'seed' in df.columns:
        # Long-form metric summary from grouped prediction counts. Report mean/SD across seed-level FPR/recall.
        grouped=report.copy()
        if 'seed' in grouped.columns:
            for metric in ('fpr','recall','precision','alert_rate'):
                if metric not in grouped: continue
                for keys,g in grouped.groupby([c for c in ('model','split','temporal_role','family') if c in grouped.columns],dropna=False):
                    vals=pd.to_numeric(g[metric],errors='coerce').dropna()
                    key=keys if isinstance(keys,tuple) else (keys,)
                    seed_rows.append({**dict(zip([c for c in ('model','split','temporal_role','family') if c in grouped.columns],key)), 'metric':metric, 'n_seed_rows':int(vals.size), 'mean':float(vals.mean()) if len(vals) else None,'sd':float(vals.std(ddof=1)) if len(vals)>1 else (0.0 if len(vals)==1 else None)})
    pd.DataFrame(seed_rows).to_csv(out/'detector_seed_metric_mean_sd.csv',index=False)
    summary={'status':'complete_descriptive','source':str(source.resolve()),'models':sorted(df['model'].dropna().astype(str).unique().tolist()),'thresholds_changed':False,'n_rows':len(df),'test_fpr_above_0_20':report[(report.get('split','')=='test') & pd.to_numeric(report.get('fpr'),errors='coerce').gt(.20)].to_dict(orient='records') if not report.empty else [],'limitations':['FPR is defined only among explicitly labeled negatives; unlabeled windows are excluded.','Injection labels are synthetic benchmark labels unless the source column proves otherwise.','This report does not tune thresholds.']}
    (out/'detector_seed_audit_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n',encoding='utf-8')
    print(json.dumps({'status':summary['status'],'n_rows':len(df),'models':summary['models'],'thresholds_changed':False},indent=2))
    return 0
if __name__=='__main__': raise SystemExit(main())

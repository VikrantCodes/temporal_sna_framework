#!/usr/bin/env python3
"""Run available v6 artifact audits and mark data-dependent gaps as blocked.

The script searches a suite directory for known artifacts, writes one summary
JSON/CSV bundle, and records missing inputs as blocked rather than passing them.
"""
from __future__ import annotations
import argparse, ast, json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import pandas as pd
from app.research.v6_completion_audit import audit_injection_records, prediction_error_table, counterfactual_dual_accounting, calibration_proxy


def first_file(root: Path, names: tuple[str,...]):
    for name in names:
        for p in root.rglob(name):
            if p.is_file(): return p
    return None

def read_json_list(path: Path):
    x=json.loads(path.read_text(encoding='utf-8'))
    if isinstance(x,list): return x
    if isinstance(x,dict):
        for key in ('records','injections','items','data'):
            if isinstance(x.get(key),list): return x[key]
    return []

def as_dict(x):
    if isinstance(x,dict): return x
    if x is None or (isinstance(x,float) and pd.isna(x)): return {}
    try:
        y=json.loads(str(x));
        if isinstance(y,dict):return y
    except Exception: pass
    try:
        y=ast.literal_eval(str(x)); return y if isinstance(y,dict) else {}
    except Exception:return {}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--suite-root',required=True)
    ap.add_argument('--output-dir',default='research_runs/v6_comprehensive_audit')
    ap.add_argument('--minimum-cf-score',type=float,default=.05)
    ap.add_argument('--independent-risk-labels',action='store_true')
    ap.add_argument('--risk-label-source',default='')
    a=ap.parse_args(); root=Path(a.suite_root).resolve(); out=Path(a.output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    statuses={}; evidence={}
    injections=first_file(root,('injections.json','injections.csv'))
    annotations=first_file(root,('window_annotations.json',))
    if injections:
        records=read_json_list(injections) if injections.suffix.lower()=='.json' else pd.read_csv(injections).to_dict(orient='records')
        label_map=None
        if annotations:
            items=json.loads(annotations.read_text(encoding='utf-8'))
            label_map={int(r['window_id']):int(bool(r.get('positive',r.get('label',0)))) for r in items if isinstance(r,dict) and r.get('window_id') is not None}
        audit=audit_injection_records(records,labels_by_window=label_map)
        (out/'injection_integrity_audit.json').write_text(json.dumps({k:v for k,v in audit.items() if k!='details'},indent=2,sort_keys=True,allow_nan=False,default=str)+'\n',encoding='utf-8')
        pd.DataFrame(audit.get('details',[])).to_csv(out/'injection_integrity_detail.csv',index=False)
        statuses['injection_integrity']=audit['status'];evidence['injections']=str(injections)
    else: statuses['injection_integrity']='blocked_missing_injections_artifact'

    predictions=first_file(root,('model_window_predictions.csv','predictions.csv'))
    if predictions:
        df=pd.read_csv(predictions)
        try:
            fpr=prediction_error_table(df);fpr.to_csv(out/'detector_fpr_by_model_seed_split_role.csv',index=False)
            statuses['detector_error_analysis']='complete_descriptive';evidence['predictions']=str(predictions)
        except Exception as exc: statuses['detector_error_analysis']=f'failed:{type(exc).__name__}:{exc}'
        if 'traditional_rule_based_risk_score' in df.columns and 'label' in df.columns:
            frame=df.copy();frame['label']=pd.to_numeric(frame['label'],errors='coerce');frame['traditional_rule_based_risk_score']=pd.to_numeric(frame['traditional_rule_based_risk_score'],errors='coerce')
            valid=frame['label'].isin([0,1])&frame['traditional_rule_based_risk_score'].between(0,1)
            risk=calibration_proxy(frame.loc[valid,'label'],frame.loc[valid,'traditional_rule_based_risk_score'],independent_labels=a.independent_risk_labels,label_source=a.risk_label_source)
            (out/'risk_calibration_proxy.json').write_text(json.dumps(risk,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n',encoding='utf-8')
            statuses['risk_calibration']=risk['status']
    else:
        statuses['detector_error_analysis']='blocked_missing_model_window_predictions'
        statuses['risk_calibration']='blocked_missing_predictions_and_independent_labels'

    cf=first_file(root,('mitigation_comparison.csv','agentic_decisions.csv','counterfactual_decisions.csv'))
    if cf:
        frame=pd.read_csv(cf); rows=[]
        for rec in frame.to_dict(orient='records'):
            nested=as_dict(rec.get('counterfactual'));decision=as_dict(rec.get('decision'))
            rows.append({**nested,**decision,**{k:v for k,v in rec.items() if k not in ('counterfactual','decision')}})
        summary=counterfactual_dual_accounting(rows,minimum_score=a.minimum_cf_score)
        (out/'counterfactual_dual_accounting.json').write_text(json.dumps({k:v for k,v in summary.items() if k!='detail'},indent=2,sort_keys=True,allow_nan=False,default=str)+'\n',encoding='utf-8')
        pd.DataFrame(summary.get('detail',[])).to_csv(out/'counterfactual_dual_accounting_detail.csv',index=False)
        statuses['counterfactual_accounting']=summary['status'];evidence['counterfactuals']=str(cf)
    else: statuses['counterfactual_accounting']='blocked_missing_counterfactual_artifact'

    labels_source_ok=bool(a.independent_risk_labels and a.risk_label_source.strip())
    statuses['independent_impact_risk_labels']='supplied_by_operator_not_independently_verified' if labels_source_ok else 'blocked_missing_independent_labels'
    statuses['native_temporal_anomaly_labels']='blocked_unless_independent_native_label_artifact_supplied'
    statuses['representation_parity']='blocked_until_matched_clean_feature_table_is_supplied'
    statuses['cross_dataset_generalization']='blocked_until_independent_target_dataset_and_labels_are_supplied'
    statuses['lm_studio_runtime']='not_verified_by_artifact_presence; run scripts/run_v6_local_lmstudio_probe.py'
    statuses['topology_twin_skill']='not_run_by_this_audit; run scripts/run_v6_topology_twin.py and inspect CI lower endpoint'
    statuses['browser_manual_acceptance']='manual_checklist_required'
    statuses['confirmatory_holdout']='not_started_by_design; do not launch until protocol and threshold/model choices are frozen'
    report={'schema_version':'v6_comprehensive_gap_audit_v1','suite_root':str(root),'status':'complete_with_explicit_blockers','scientific_claim':'artifact integrity and descriptive diagnostics only; no automatic scientific pass','phase_status':statuses,'evidence_files':evidence,'rules':['Missing artifacts become blocked, not pass.','No thresholds are changed.','Synthetic injection labels do not count as native temporal anomaly labels.','Traditional rule-based risk scores do not count as independent impact-risk probabilities.','The confirmatory holdout is deliberately not run by this audit.']}
    (out/'v6_comprehensive_gap_audit.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n',encoding='utf-8')
    pd.DataFrame([{'phase':k,'status':v,'artifact':evidence.get(k.replace('_integrity','').replace('_error_analysis',''),None)} for k,v in statuses.items()]).to_csv(out/'v6_comprehensive_gap_audit_status.csv',index=False)
    print(json.dumps({'status':report['status'],'suite_root':str(root),'output_dir':str(out),'phase_status':statuses},indent=2,default=str));return 0
if __name__=='__main__': raise SystemExit(main())

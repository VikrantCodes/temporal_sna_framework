#!/usr/bin/env python3
"""Audit injection IDs, observed target windows, success flags and volume ratios for a run or multi-seed suite."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import pandas as pd
from app.research.v6_completion_audit import audit_injection_records, EXPECTED_INJECTION_FAMILIES


def read_records(path: Path):
    if path.suffix.lower() == '.csv': return pd.read_csv(path).to_dict(orient='records')
    obj = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(obj, list): return obj
    if isinstance(obj, dict):
        for key in ('injections', 'records', 'items', 'data'):
            if isinstance(obj.get(key), list): return obj[key]
    raise ValueError(f'Expected a JSON list or object with injections/records/items/data list: {path}')

def labels_from(path):
    if not path or not Path(path).is_file(): return None
    payload=json.loads(Path(path).read_text(encoding='utf-8'))
    return {int(r['window_id']):int(bool(r.get('positive',r.get('label',0)))) for r in payload if isinstance(r,dict) and r.get('window_id') is not None}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--injections', required=True, help='Injection JSON/CSV path, or run/suite directory containing injections.json artifacts')
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--annotations', help='Optional window_annotations.json; for directories sibling annotations are discovered per run')
    ap.add_argument('--volume-tolerance', type=float, default=.05)
    a=ap.parse_args(); src=Path(a.injections).expanduser().resolve(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    if src.is_dir():
        sources=sorted(p for p in src.rglob('injections.json') if p.is_file())
        sources += sorted(p for p in src.rglob('injections.csv') if p.is_file())
        sources=sorted(set(sources))
    elif src.is_file(): sources=[src]
    else: raise SystemExit(f'Input does not exist: {src}')
    if not sources: raise SystemExit(f'No injections.json/injections.csv artifacts found under {src}')
    all_records=[]; all_details=[]; per_run=[]
    for path in sources:
        records=read_records(path)
        sibling=Path(a.annotations).resolve() if a.annotations and len(sources)==1 else path.parent/'window_annotations.json'
        labels=labels_from(sibling)
        run_families=sorted({str(r.get('anomaly_type','')).upper() for r in records if r.get('anomaly_type')})
        # Per-run checks include target labels from that run only; families_per_partition may rotate by seed.
        local=audit_injection_records(records,labels_by_window=labels,volume_tolerance=a.volume_tolerance,expected_families=run_families or EXPECTED_INJECTION_FAMILIES)
        for detail in local.get('details',[]): all_details.append({'source_artifact':str(path),**detail})
        for record in records: all_records.append({**record,'_source_artifact':str(path)})
        per_run.append({'source_artifact':str(path),'records_seen':len(records),'families_present':run_families,'record_issue_count':local.get('record_issue_count',0),'duplicate_injection_ids':local.get('duplicate_injection_ids',[]),'status':local.get('status')})
    # Aggregate family coverage across a suite while retaining per-run target-label checks above.
    global_rows=[{k:v for k,v in r.items() if k!='_source_artifact'} for r in all_records]
    aggregate=audit_injection_records(global_rows,volume_tolerance=a.volume_tolerance,expected_families=EXPECTED_INJECTION_FAMILIES)
    run_issues=sum(int(r.get('record_issue_count',0)) for r in per_run)
    family_missing=aggregate.get('families_not_seen_in_this_run',[])
    report={k:v for k,v in aggregate.items() if k!='details'}
    report.update({'input_root_or_file':str(src),'source_artifact_count':len(sources),'source_artifacts':[str(p) for p in sources],'per_run_evidence':per_run,'per_run_record_issue_count':run_issues,'detail_rows_with_run_scoping':len(all_details),'families_missing_across_all_supplied_artifacts':family_missing,'source_label_semantics':'family execution is based on injection records; synthetic injection labels are not native social-abuse labels','target_label_audit_semantics':'window label checks are evaluated within each originating run to avoid mixing repeated window IDs across seeds'})
    (out/'injection_integrity_audit.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n',encoding='utf-8')
    pd.DataFrame(all_details).to_csv(out/'injection_integrity_detail.csv',index=False)
    print(json.dumps({k:report.get(k) for k in ('status','records_seen','source_artifact_count','families_present','families_missing_across_all_supplied_artifacts','record_issue_count','per_run_record_issue_count','duplicate_injection_ids')},indent=2))
    # Status 0 means audit completed; consumers must inspect status/issues before scientific use.
    return 0 if report.get('status') in {'complete','complete_with_issues'} else 2
if __name__=='__main__': raise SystemExit(main())

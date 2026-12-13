#!/usr/bin/env python3
"""Separate implementation availability from per-run and multi-seed execution evidence."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from app.research.v6_completion_audit import EXPECTED_INJECTION_FAMILIES

MODULES={
 'Leiden adapter':'app/sna/leiden_adapter.py',
 'Incremental community tracker':'app/sna/incremental_communities.py',
 'SNA extension bridge metrics':'app/research/sna_extensions.py',
 'Pipeline observer sidecar':'app/research/v6_pipeline_observer.py',
 'Counterfactual dual accounting':'app/research/v6_completion_audit.py',
 'Detector FPR audit':'scripts/run_v6_detector_seed_audit.py',
 'LM Studio probe':'scripts/run_v6_local_lmstudio_probe.py',
 'Topology twin runner':'scripts/run_v6_topology_twin.py',
}

def _records(path: Path):
    payload=json.loads(path.read_text(encoding='utf-8'))
    if isinstance(payload,list): return [r for r in payload if isinstance(r,dict)]
    if isinstance(payload,dict):
        for key in ('records','injections','items','data'):
            if isinstance(payload.get(key),list): return [r for r in payload[key] if isinstance(r,dict)]
    return []

def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--project-root',default='.'); ap.add_argument('--suite-root'); ap.add_argument('--output-dir',default='research_runs/v6_module_inventory'); ap.add_argument('--update-csv'); a=ap.parse_args()
 root=Path(a.project_root).resolve(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
 sources=[]; executed=set(); per_run=[]
 if a.suite_root:
  suite=Path(a.suite_root).resolve()
  candidates=sorted(p for p in suite.rglob('injections.json') if p.is_file())
  # Avoid consuming audits copied below the suite output itself.
  candidates=[p for p in candidates if 'benchmark' in p.parts or p.name=='injections.json']
  for path in candidates:
   try: records=_records(path)
   except Exception as exc:
    per_run.append({'artifact':str(path),'status':'unreadable','error':f'{type(exc).__name__}: {exc}'})
    continue
   families=sorted({str(r.get('anomaly_type','')).upper() for r in records if r.get('anomaly_type')})
   executed.update(families); sources.append(str(path))
   per_run.append({'artifact':str(path),'record_count':len(records),'families_present':families,'status':'records_found' if records else 'empty_records'})
 rows=[]
 for family in EXPECTED_INJECTION_FAMILIES:
  rows.append({'item_type':'injection_family','item':family,'source_present':(root/'experiments'/'severity.py').exists(),'implemented_status':'IMPLEMENTED' if (root/'experiments'/'severity.py').exists() else 'MISSING','execution_status':'OBSERVED_IN_SUITE' if family in executed else ('NOT_CHECKED_NO_SUITE' if not a.suite_root else 'NOT_OBSERVED_IN_SUPPLIED_SUITE'),'evidence_source':';'.join(sources) if family in executed else None})
 for label,rel in MODULES.items():
  present=(root/rel).exists(); rows.append({'item_type':'module','item':label,'source_present':present,'implemented_status':'SOURCE_PRESENT_REQUIRES_TESTS' if present else 'MISSING','execution_status':'NOT_IMPLIED_BY_SOURCE_PRESENCE','evidence_source':rel})
 with (out/'v6_module_inventory.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)
 summary={'status':'complete_source_and_optional_run_inventory','project_root':str(root),'suite_root':str(Path(a.suite_root).resolve()) if a.suite_root else None,'expected_injection_families':len(EXPECTED_INJECTION_FAMILIES),'families_observed_in_suite':sorted(executed),'families_missing_from_suite':sorted(set(EXPECTED_INJECTION_FAMILIES)-executed) if a.suite_root else None,'injection_artifact_count':len(sources),'injection_artifacts':sources,'per_run_evidence':per_run,'family_count_semantics':'implemented family count is distinct from observed family execution; presence in injections.json is execution evidence, not proof of injection success or detector effectiveness','module_presence_is_not_empirical_validation':True,'csv':str((out/'v6_module_inventory.csv').resolve())}
 (out/'v6_module_inventory_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n',encoding='utf-8')
 if a.update_csv:
  path=Path(a.update_csv); text=path.read_text(encoding='utf-8'); old='Six families executed'; new='Ten families implemented; executed-family count is suite-evidence dependent'
  if old in text: path.write_text(text.replace(old,new),encoding='utf-8'); summary['status_csv_updated']=str(path.resolve())
  else: summary['status_csv_update']='no exact stale phrase found; source CSV left unchanged'
 print(json.dumps(summary,indent=2));return 0
if __name__=='__main__': raise SystemExit(main())

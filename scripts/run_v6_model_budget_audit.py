#!/usr/bin/env python3
"""Report training-budget/hyperparameter differences across configured research models."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import yaml

FIELDS=('epochs','max_epochs','num_epochs','batch_size','learning_rate','lr','optimizer','weight_decay','early_stopping_patience','patience','train_fraction','window_size','lookback','hidden_dim','embedding_dim')

def flatten(config, prefix=''):
 out={}
 if isinstance(config,dict):
  for k,v in config.items():
   key=f'{prefix}.{k}' if prefix else str(k)
   if isinstance(v,dict): out.update(flatten(v,key))
   elif k in FIELDS: out[key]=v
 return out

def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--config',default='app/config/research.yaml'); ap.add_argument('--output-dir',default='research_runs/v6_model_budget_audit'); a=ap.parse_args()
 cfg=yaml.safe_load(Path(a.config).read_text(encoding='utf-8')) or {}; models=cfg.get('models',{}) or {}; rows=[]
 for name,mc in models.items():
  if not isinstance(mc,dict): continue
  family=str(mc.get('family','unknown')).lower()
  if family not in {'ml','dl','gnn','deep_learning','graph_neural_network'}: continue
  vals=flatten(mc)
  rows.append({'model':str(name),'family':family,'enabled':bool(mc.get('enabled',True)),'budget_fields':vals})
 fields=sorted({k for r in rows for k in r['budget_fields']})
 comparisons={}
 for field in fields:
  observed={r['model']:r['budget_fields'].get(field) for r in rows if field in r['budget_fields']}
  if len({json.dumps(v,sort_keys=True,default=str) for v in observed.values()})>1: comparisons[field]={'status':'DIFFERS_REVIEW_REQUIRED','values':observed}
  else: comparisons[field]={'status':'MATCHED_OR_SINGLE_VALUE','values':observed}
 report={'status':'complete_configuration_inventory','source':str(Path(a.config).resolve()),'models':rows,'differences':comparisons,'equal_budget_claim_allowed':bool(rows) and not any(v['status']=='DIFFERS_REVIEW_REQUIRED' for v in comparisons.values()),'interpretation':'Configuration field equality is not a full fairness proof; model-specific capacity, fit time, early stopping, input shape, hyperparameter search budget and completed epoch counts need to be reviewed jointly. This script does not alter hyperparameters or rerun models.'}
 out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);(out/'model_budget_audit.json').write_text(json.dumps(report,indent=2,sort_keys=True,default=str)+'\n',encoding='utf-8');print(json.dumps({'status':report['status'],'model_count':len(rows),'differing_fields':[k for k,v in comparisons.items() if v['status']=='DIFFERS_REVIEW_REQUIRED'],'equal_budget_claim_allowed':report['equal_budget_claim_allowed']},indent=2));return 0 if rows else 2
if __name__=='__main__': raise SystemExit(main())

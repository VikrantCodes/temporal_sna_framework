#!/usr/bin/env python3
"""Run graph-copy Monte Carlo cascade/mitigation sensitivity analysis on an edge CSV."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pandas as pd
import networkx as nx
from app.research.cascade_simulation import compare_cascade_actions

def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--edges',required=True,help='CSV with source,target and optional activation_probability columns'); ap.add_argument('--seed-node',action='append',required=True,help='Repeat for each initial activation node; values are strings'); ap.add_argument('--output',required=True); ap.add_argument('--trials',type=int,default=1000); ap.add_argument('--default-probability',type=float,default=.1); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--max-depth',type=int,default=2); ap.add_argument('--max-children',type=int,default=5); ap.add_argument('--quarantine-mode',choices=['soft','hard'],default='hard'); ap.add_argument('--rate-limit-max-out',type=int,default=5); a=ap.parse_args()
 source=Path(a.edges); df=pd.read_csv(source)
 for col in ('source','target'):
  if col not in df.columns: raise ValueError(f'edge CSV requires column {col!r}')
 G=nx.DiGraph()
 for row in df.to_dict(orient='records'):
  attrs={}
  if row.get('activation_probability') is not None and pd.notna(row.get('activation_probability')): attrs['activation_probability']=float(row['activation_probability'])
  G.add_edge(str(row['source']),str(row['target']),**attrs)
 result=compare_cascade_actions(G,a.seed_node,trials=a.trials,default_probability=a.default_probability,seed=a.seed,max_depth=a.max_depth,max_children=a.max_children,quarantine_mode=a.quarantine_mode,rate_limit_max_out=a.rate_limit_max_out)
 result['input_csv']=str(source.resolve()); result['input_sha256']=__import__('hashlib').sha256(source.read_bytes()).hexdigest(); out=Path(a.output).resolve(); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n',encoding='utf-8'); print(json.dumps({'status':result['status'],'output':str(out),'causal_claim':False,'real_outcome_data_used':False},indent=2))
if __name__=='__main__': main()

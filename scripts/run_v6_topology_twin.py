#!/usr/bin/env python3
"""Execute topology-twin skill evaluation on real events from a configured adapter."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from app.research.orchestrator import ResearchOrchestrator
from app.research.representation import RepresentationBuilder
from app.research.topology_digital_twin import run_topology_digital_twin


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default='app/config/research.yaml')
    ap.add_argument('--overlay',action='append',default=[])
    ap.add_argument('--output-dir',default='research_runs/v6_topology_twin_dev')
    ap.add_argument('--max-windows',type=int,default=None)
    ap.add_argument('--bootstrap-samples',type=int,default=2000)
    ap.add_argument('--lookback',type=int,default=4)
    ap.add_argument('--confirmatory-unseen-holdout',action='store_true',help='Operator attestation only. Do not use unless protocol is frozen and data was never inspected.')
    a=ap.parse_args()
    config=ResearchOrchestrator.load_config(Path(a.config),overlays=[Path(x) for x in a.overlay])
    builder=RepresentationBuilder(config)
    events=builder.load_events()
    stream_cfg=config.get('stream',{}) or {}
    window_seconds=max(1,int(stream_cfg.get('window_minutes',60))*60)
    result=run_topology_digital_twin(events,a.output_dir,window_seconds=window_seconds,max_windows=a.max_windows,lookback=a.lookback,bootstrap_samples=a.bootstrap_samples,confirmatory_unseen_holdout=a.confirmatory_unseen_holdout)
    print(json.dumps({'execution_status':result.get('status'),'skill_gate_status':result.get('skill_gate_status', result.get('held_out_skill_gate',{}).get('status')),'n_windows':result.get('n_windows'),'selected_model':result.get('forecast_selection',{}).get('selected_model'),'skill_ci':result.get('forecast_selection',{}).get('moving_block_bootstrap_skill_ci'),'confirmatory_gate_pass':result.get('confirmatory_gate_pass', result.get('forecast_selection',{}).get('moving_block_bootstrap_skill_ci',{}).get('confirmatory_gate_pass'))},indent=2,default=str))
    return 0 if result.get('status')=='COMPLETE_REVIEW_REQUIRED' else 2
if __name__=='__main__': raise SystemExit(main())

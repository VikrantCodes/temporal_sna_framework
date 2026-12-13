#!/usr/bin/env python3
"""Run the topology Twin explicitly on SNAP CollegeMsg, not the default HIGGS config."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='app/config/research.yaml')
    ap.add_argument('--dataset-file', default='data/public/CollegeMsg.txt.gz')
    ap.add_argument('--window-minutes', type=int, default=360)
    ap.add_argument('--max-windows', type=int, default=None)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--lookback', type=int, default=4)
    ap.add_argument('--bootstrap-samples', type=int, default=2000)
    ap.add_argument('--bootstrap-seed', type=int, default=42)
    args = ap.parse_args()
    dataset = Path(args.dataset_file).expanduser().resolve()
    if not dataset.is_file(): raise SystemExit(f'CollegeMsg data file not found: {dataset}')
    if args.window_minutes < 1: ap.error('--window-minutes must be positive')
    from app.ingestion import ADAPTER_REGISTRY
    from app.ingestion.college_msg_adapter import CollegeMsgTemporalAdapter
    ADAPTER_REGISTRY['college_msg_public'] = CollegeMsgTemporalAdapter
    from app.research.orchestrator import ResearchOrchestrator
    from app.research.representation import RepresentationBuilder
    from app.research.topology_digital_twin import run_topology_digital_twin
    config_path = Path(args.config).expanduser().resolve()
    config = ResearchOrchestrator.load_config(config_path)
    config.setdefault('dataset', {}).update({'name':'public_collegemsg_temporal','adapter':'college_msg_public','file_path':str(dataset),'allow_self_loops':False,'deduplicate':True})
    config.setdefault('preprocessing', {}).setdefault('normalizer', {})['lowercase_nodes'] = False
    config.setdefault('stream', {})['window_minutes'] = int(args.window_minutes)
    config['stream']['replay_speed'] = 'fast'
    config.setdefault('run', {})['max_windows'] = args.max_windows
    out = Path(args.output_dir).expanduser().resolve()
    builder = RepresentationBuilder(config)
    events = builder.load_events()
    result = run_topology_digital_twin(events, out, window_seconds=int(args.window_minutes)*60, max_windows=args.max_windows, lookback=args.lookback, bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.bootstrap_seed, confirmatory_unseen_holdout=False)
    if not isinstance(result, dict): result = {}
    report_path = out / 'topology_twin_report.json'
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding='utf-8'))
    else:
        report = result
    ci = ((report.get('forecast_selection') or {}).get('moving_block_bootstrap_skill_ci') if isinstance(report.get('forecast_selection'), dict) else None)
    from app.research.topology_twin_runtime_bridge import compute_twin_skill_ci_from_artifacts, classify_skill_gate
    recovered = compute_twin_skill_ci_from_artifacts(out, report, n_bootstrap=args.bootstrap_samples, seed=args.bootstrap_seed)
    if recovered.get('skill') is not None and recovered.get('ci_low') is not None and recovered.get('ci_high') is not None:
        ci = recovered
    gate = classify_skill_gate(ci if isinstance(ci, dict) else {})
    gate.update({'confirmatory_gate_pass':False, 'confirmatory_unseen_holdout_attested':False, 'native_anomaly_labels_available':False, 'causal_intervention_effects_validated':False, 'source_dataset':'SNAP CollegeMsg', 'source_dataset_sha256':__import__('hashlib').sha256(dataset.read_bytes()).hexdigest(), 'confirmatory_interpretation':'Development result only; this command never attests or consumes the confirmatory holdout.'})
    if not isinstance(report.get('forecast_selection'), dict): report['forecast_selection'] = {}
    report['forecast_selection']['moving_block_bootstrap_skill_ci'] = ci if isinstance(ci,dict) else {'recovery_status':'blocked','recovery_reason':'CI and saved prediction artifacts unavailable'}
    report['held_out_skill_gate'] = {**(ci if isinstance(ci,dict) else {}), **gate}
    report['skill_gate_status'] = gate['status']
    report['confirmatory_gate_pass'] = False
    report['source_dataset'] = {'name':'SNAP CollegeMsg','adapter':'college_msg_public','file_path':str(dataset),'sha256':gate['source_dataset_sha256'],'native_anomaly_labels_available':False}
    report['development_only'] = True
    out.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False, default=str)+'\n', encoding='utf-8')
    (out/'topology_twin_gate.json').write_text(json.dumps(gate, indent=2, sort_keys=True, allow_nan=False, default=str)+'\n', encoding='utf-8')
    print(json.dumps({'status':result.get('status'),'skill_gate_status':gate.get('status'),'n_windows':report.get('n_windows'),'skill_vs_persistence':gate.get('skill_vs_persistence'),'ci95_low':gate.get('ci95_low'),'ci95_high':gate.get('ci95_high'),'confirmatory_gate_pass':False,'dataset':'SNAP CollegeMsg','report':str(report_path)},indent=2,default=str))
    return 0 if report.get('status') in {'COMPLETE_REVIEW_REQUIRED','complete','COMPLETE'} else 2
if __name__ == '__main__': raise SystemExit(main())

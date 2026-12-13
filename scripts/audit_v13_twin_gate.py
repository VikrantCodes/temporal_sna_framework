#!/usr/bin/env python3
"""Audit a saved Twin held-out skill gate, recovering CI from saved artifacts if needed."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from app.research.topology_twin_runtime_bridge import compute_twin_skill_ci_from_artifacts, classify_skill_gate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report', default='research_runs/v6_topology_twin_dev/topology_twin_report.json')
    ap.add_argument('--output', default='')
    ap.add_argument('--bootstrap-samples', type=int, default=2000)
    ap.add_argument('--block-length', type=int, default=None)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    p = Path(a.report).expanduser().resolve()
    if not p.is_file():
        print(json.dumps({'status':'INCONCLUSIVE_HELDOUT_SKILL','error':f'report not found: {p}'},indent=2))
        return 2
    report = json.loads(p.read_text(encoding='utf-8'))
    fs = report.get('forecast_selection') if isinstance(report.get('forecast_selection'),dict) else {}
    ci = fs.get('moving_block_bootstrap_skill_ci')
    # Recompute on the paired held-out predictions if the report schema lacks a
    # scale-provenance CI. This fixes old local Twin versions without rerunning fit.
    if not isinstance(ci,dict) or ci.get('skill_definition') != 'pooled RMSE skill across training-standardized target metrics; per-metric mean and population SD fitted only on chronological training target rows':
        recovered = compute_twin_skill_ci_from_artifacts(p.parent, report, n_bootstrap=max(100,a.bootstrap_samples), block_length=a.block_length, seed=a.seed)
        if recovered.get('recovery_status') == 'recomputed_from_saved_heldout_predictions':
            ci = recovered
        elif isinstance(ci,dict):
            ci = {**ci, 'audit_recovery': recovered}
        else:
            ci = recovered
    gate = classify_skill_gate(ci)
    gate.update({
        'source_report':str(p), 'source_run_status':report.get('status'),
        'native_anomaly_labels_available':report.get('native_anomaly_labels_available',False),
        'causal_intervention_effects_validated':report.get('causal_intervention_effects_validated',False),
        'confirmatory_gate_pass':bool(ci.get('confirmatory_unseen_holdout_attested',False) and gate['status']=='PASS_HELDOUT_SKILL_WITH_CI'),
        'confirmatory_interpretation':'Operator attestation is not independently verifiable. A development split is not a new unseen confirmatory dataset.',
        'ci_source':ci.get('recovery_status',ci.get('status','existing_report_payload')),
        'skill_definition':ci.get('skill_definition'),
        'recovery_reason':ci.get('recovery_reason'),
    })
    out=Path(a.output).expanduser().resolve() if a.output else p.with_name('topology_twin_gate_audit.json')
    out.write_text(json.dumps(gate,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(gate,indent=2)); print(f'Saved: {out}')
    return 0 if gate['status']=='PASS_HELDOUT_SKILL_WITH_CI' else 2
if __name__=='__main__': raise SystemExit(main())

#!/usr/bin/env python3
"""Run the complete *development* workflow on public SNAP CollegeMsg.

This orchestrator executes matched volume-changing / volume-preserving seed suites,
optional local LM Studio policy pilot, pipeline observer, CollegeMsg topology Twin,
per-family/seed diagnostics, and release checks. It never consumes the one-shot
confirmatory holdout and never promotes synthetic labels to native social-abuse labels.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, re, subprocess, sys, traceback, math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

DEFAULT_SEEDS = [1701, 1801, 1901, 2001, 2101, 2201, 2301, 2401, 2501, 2601]
SUPPLEMENTAL_SEEDS = [2701, 2801, 2901, 3001, 3101]


def _json_safe(value: Any) -> Any:
    """Convert NumPy/pandas scalars, paths and non-finite numbers to strict JSON."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "isoformat") and callable(value.isoformat):
        try:
            return value.isoformat()
        except Exception:
            pass
    return str(value)

def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_value = _json_safe(value)
    path.write_text(json.dumps(safe_value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def detector_family_metric_scope(prediction_artifact_count: int, prediction_rows: int) -> dict:
    """State valid interpretation boundaries for detector-family summaries."""
    return {
        'schema_version': 'v6_detector_family_metric_scope_v1',
        'thresholds_changed': False,
        'model_algorithm_family_semantics': 'The model-family or model column groups detector algorithms; it must not be interpreted as an injected anomaly family.',
        'active_anomaly_family_recall': 'Computed only for positive-labeled rows with a source-provided active anomaly family field.',
        'per_family_false_positive_rate': 'NOT_COMPUTED: valid per-family FPR requires family-matched negative controls or a prespecified one-vs-rest label contract; generic clean rows are not assigned to an anomaly family.',
        'native_anomaly_labels_available': False,
        'label_provenance': 'Controlled injection labels over CollegeMsg interaction history; not native social abuse ground truth.',
        'prediction_artifacts_seen': int(prediction_artifact_count),
        'prediction_rows': int(prediction_rows),
    }


def risk_calibration_condition_status(command_status: dict, audit_payload: dict | None) -> dict:
    """Require actual finite labelled rows; process exit code alone is insufficient."""
    audit_payload = audit_payload if isinstance(audit_payload, dict) else {}
    injected = audit_payload.get('injected') if isinstance(audit_payload.get('injected'), dict) else {}
    by_split = injected.get('by_split') if isinstance(injected.get('by_split'), dict) else {}
    valid_rows = 0
    rows_by_split = {}
    for split_name, split_data in by_split.items():
        split_data = split_data if isinstance(split_data, dict) else {}
        try:
            count = max(0, int(split_data.get('n') or 0))
        except (TypeError, ValueError, OverflowError):
            count = 0
        valid_rows += count
        rows_by_split[str(split_name)] = {'n_valid': count, 'proxy_status': split_data.get('status')}
    if command_status.get('returncode') != 0:
        status = 'failed'
    elif valid_rows > 0 and audit_payload.get('status') == 'complete_descriptive':
        status = 'complete_descriptive'
    else:
        status = 'blocked_no_valid_synthetic_labelled_risk_rows'
    return {
        **command_status, 'status': status, 'valid_labelled_rows': valid_rows,
        'valid_rows_by_split': rows_by_split,
        'scientific_scope': 'synthetic rule-derived risk proxy only; not independent impact-risk calibration',
        'independent_impact_labels_available': False,
    }

def _import_public_runner():
    scripts_dir = ROOT / 'scripts'
    sys.path.insert(0, str(scripts_dir))
    try:
        import run_public_dataset_realtime_simulation as module
        return module
    except Exception:
        script = scripts_dir / 'run_public_dataset_realtime_simulation.py'
        if not script.is_file(): raise
        spec = importlib.util.spec_from_file_location('temporal_sna_public_runner', script)
        if spec is None or spec.loader is None: raise RuntimeError(f'Cannot import public dataset runner: {script}')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module


def _parse_seeds(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(',') if x.strip()]
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError('seeds must be a non-empty list of unique integers')
    return values


def _normalize_family_seed_lists(protocol: dict, base_config_path: Path, family_order: list[str]) -> dict:
    """Align explicit per-family seeds to the actual benchmark family order.

    Older configs can contain seeds for only six families. Preserve the old
    family-to-seed mapping by reading the base config's original family list,
    then add deterministic seeds only for newly introduced families.
    """
    import yaml
    path = Path(base_config_path).expanduser()
    base_doc = yaml.safe_load(path.read_text(encoding='utf-8')) if path.is_file() else {}
    base_doc = base_doc if isinstance(base_doc, dict) else {}
    base_benchmark = base_doc.get('benchmark', {}) if isinstance(base_doc.get('benchmark', {}), dict) else {}
    base_protocol = base_benchmark.get('protocol', {}) if isinstance(base_benchmark.get('protocol', {}), dict) else {}
    source_families = base_protocol.get('anomaly_families')
    if not source_families:
        source_templates = base_benchmark.get('injection_templates') or base_benchmark.get('injections') or []
        source_families = [x.get('anomaly_type') for x in source_templates if isinstance(x, dict) and x.get('anomaly_type')]
    source_families = [str(x).upper() for x in (source_families or [])]
    target_families = [str(x).upper() for x in family_order]
    families_per_partition = int(protocol.get('families_per_partition', 3))
    stride = max(1, int(protocol.get('seed_stride', 100)))
    audit = {
        'schema_version': 'v6_family_seed_alignment_v1', 'source_config': str(path),
        'source_family_order': source_families, 'target_family_order': target_families,
        'families_per_partition': families_per_partition, 'partitions': {},
    }
    # Reserve both partitions' explicitly configured seeds before generating any
    # new values. Otherwise an appended validation seed could collide with an
    # existing test seed (for example validation=1001 and test=1001).
    reserved_seed_values = set()
    for reserve_key in ('validation_seeds', 'test_seeds'):
        reserve_raw = protocol.get(reserve_key)
        if reserve_raw is not None:
            try:
                reserved_seed_values.update(int(x) for x in reserve_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{reserve_key} must be a list of integers; received {reserve_raw!r}') from exc
    for partition, default_base in (('validation', 101), ('test', 1001)):
        key = f'{partition}_seeds'
        raw = protocol.get(key)
        if raw is None:
            audit['partitions'][partition] = {'mode': 'implicit_seed_generation', 'output_count': None}
            continue
        try:
            values = [int(x) for x in raw]
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{key} must be a list of integers; received {raw!r}') from exc
        count = len(values)
        if count == families_per_partition:
            protocol[key] = values
            audit['partitions'][partition] = {
                'mode': 'selected_partition_seed_values', 'input_count': count,
                'output_count': count, 'output_seeds': values,
            }
            continue
        seed_by_family = dict(zip(source_families, values)) if source_families and len(source_families) == count else {}
        if seed_by_family and set(target_families).issubset(set(source_families)):
            aligned = [seed_by_family[fam] for fam in target_families]
            mode = 'reordered_by_family_identity'
            generated = {}
        elif seed_by_family and set(source_families).issubset(set(target_families)):
            used = set(reserved_seed_values)
            candidate = max(values, default=default_base - stride) + stride
            generated = {}
            for fam in target_families:
                if fam not in seed_by_family:
                    while candidate in used:
                        candidate += stride
                    seed_by_family[fam] = candidate
                    generated[fam] = candidate
                    used.add(candidate)
                    reserved_seed_values.add(candidate)
                    candidate += stride
            aligned = [seed_by_family[fam] for fam in target_families]
            mode = 'expanded_legacy_family_seed_list'
        elif count == len(target_families):
            aligned = values
            generated = {}
            mode = 'already_target_family_aligned'
        else:
            raise ValueError(
                f'{key} has {count} values; expected {families_per_partition} selected values or '
                f'{len(target_families)} family-aligned values. Could not map legacy values by family identity '
                f'from source families {source_families!r}; refusing to guess.'
            )
        if len(aligned) != len(target_families):
            raise ValueError(f'{key} normalization produced {len(aligned)} values for {len(target_families)} families')
        protocol[key] = aligned
        audit['partitions'][partition] = {
            'mode': mode, 'input_count': count, 'output_count': len(aligned), 'output_seeds': aligned,
            'generated_family_seeds': generated,
            'source_family_mapping': {fam: value for fam, value in seed_by_family.items()} if seed_by_family else {},
        }
    protocol['_v6_family_seed_alignment_audit'] = audit
    return audit


def _install_family_rotation_map(protocol: dict, seeds: list[int], family_count: int) -> dict:
    """Assign reproducible family offsets by suite order, not seed modulo."""
    if family_count < 1:
        raise ValueError('family_count must be positive')
    values = [int(x) for x in seeds]
    if len(values) != len(set(values)):
        raise ValueError('seed list used for family rotation must not contain duplicates')
    mapping = {str(seed): index % family_count for index, seed in enumerate(values)}
    protocol['_family_rotation_offset_by_seed'] = mapping
    protocol['_family_rotation_offset_base'] = len(values)
    return mapping


def _effective_config(config_path: Path, overlays: list[Path], dataset: Path, window_minutes: int,
                      artifact_root: Path, family_overlay: Path, preserve_volume: bool,
                      args, *, agentic: bool = False) -> dict:
    import yaml
    from app.research.orchestrator import ResearchOrchestrator
    reference_overlay = ROOT / 'research_reference_models_integrated_overlay.yaml'
    all_overlays = list(overlays) + ([reference_overlay] if reference_overlay.is_file() else []) + [family_overlay, ROOT / 'research_public_dataset_realtime_overlay.yaml']
    missing = [str(p) for p in all_overlays if not p.is_file()]
    if missing:
        raise FileNotFoundError('Required overlays missing: ' + ', '.join(missing))
    cfg = ResearchOrchestrator.load_config(config_path, overlays=all_overlays)
    family_doc = yaml.safe_load(family_overlay.read_text(encoding='utf-8')) or {}
    benchmark_overlay = family_doc.get('benchmark', {}) or {}
    templates = [dict(x) for x in benchmark_overlay.get('injection_templates', []) if isinstance(x, dict)]
    if not templates:
        raise RuntimeError(f'No injection templates in {family_overlay}')
    expected = set(__import__('app.research.v6_development_workflow', fromlist=['EXPECTED_INJECTION_FAMILIES']).EXPECTED_INJECTION_FAMILIES)
    observed_templates = {str(x.get('anomaly_type', '')).upper() for x in templates}
    missing_templates = sorted(expected - observed_templates)
    if missing_templates:
        raise RuntimeError(f'Family overlay does not define all 10 families: {missing_templates}')
    for item in templates:
        item['preserve_volume'] = bool(preserve_volume)
    cfg.setdefault('dataset', {}).update({
        'name': 'public_collegemsg_temporal', 'adapter': 'college_msg_public',
        'file_path': str(dataset.resolve()), 'allow_self_loops': False, 'deduplicate': True,
    })
    cfg.setdefault('preprocessing', {}).setdefault('normalizer', {})['lowercase_nodes'] = False
    stream = cfg.setdefault('stream', {})
    stream['window_minutes'] = int(window_minutes); stream['replay_speed'] = 'real_time'
    cfg.setdefault('benchmark', {})['enabled'] = True
    cfg['benchmark']['injector_backend'] = 'realistic_temporal_v3'
    cfg['benchmark']['volume_preservation_tolerance'] = 0.05
    cfg['benchmark']['injection_templates'] = templates
    protocol = cfg['benchmark'].setdefault('protocol', {})
    protocol['name'] = 'balanced_recovery_isolated_family_v3'
    protocol['randomize_target_windows'] = True
    protocol['families_per_partition'] = 3
    protocol['anomaly_families'] = sorted(expected)
    _normalize_family_seed_lists(protocol, config_path, list(protocol['anomaly_families']))
    _install_family_rotation_map(protocol, list(args.seeds) + list(args.supplemental_seeds), len(templates))
    # Advanced graph features are opted in for this separate development track.
    cfg.setdefault('sna_extended', {}).update({'enabled': True, 'include_in_model_features': True})
    cfg.setdefault('streaming_metrics', {}).update({'enabled': True, 'capture_events': False})
    cfg.setdefault('run', {})['artifact_root'] = str(artifact_root.resolve())
    cfg['run']['benchmark_mode'] = 'on'
    if args.max_windows is not None: cfg['run']['max_windows'] = int(args.max_windows)
    else: cfg['run']['max_windows'] = None
    # The Twin is run once on the explicit source dataset by its own CLI, not once per seed.
    cfg.setdefault('ai_twin', {})['enabled'] = False
    cfg.setdefault('agentic', {}).update({'enabled': bool(agentic), 'local_only': True})
    cfg['agentic'].setdefault('lm_studio', {})['enabled'] = bool(agentic)
    cfg['agentic']['lm_studio'].update({'base_url':'http://127.0.0.1:1234', 'model':args.lm_model, 'timeout_seconds':120, 'max_tokens':300, 'temperature':0.0})
    cfg.setdefault('mitigation_comparison', {}).update({'enabled': bool(agentic), 'require_agentic': bool(agentic), 'sample_size': int(args.agentic_sample_size)})
    if agentic:
        cfg['mitigation_comparison']['fixed_controls'] = [
            {'name':'fixed_no_action','action':'NO_ACTION','parameters':{}},
            {'name':'fixed_edge_downweight_0_5','action':'EDGE_DOWNWEIGHTING','parameters':{'factor':0.5}},
            {'name':'fixed_edge_prune_50','action':'EDGE_PRUNING','parameters':{'max_edges':50}},
            {'name':'fixed_throttle_5','action':'NODE_ACTIVITY_THROTTLING','parameters':{'max_out_edges':5}},
        ]
    cfg.setdefault('collective_controller', {}).setdefault('reasoner', {})['enabled'] = False
    return cfg


def augment_injection_success_rows(records: list[dict]) -> list[dict]:
    """Attach an explicit application flag from recorded operation-effect evidence.

    This flag means the controlled injector recorded an operation with at least one
    measurable side-effect proxy; it is not a claim that a real-world anomaly exists
    or that a detector detected it correctly.
    """
    for row in records:
        if not isinstance(row, dict):
            continue
        if any(k in row for k in ('injection_success', 'success', 'applied', 'injected')):
            continue
        def count_value(name):
            try: return max(0, int(row.get(name) or 0))
            except (TypeError, ValueError, OverflowError): return 0
        n_generated = count_value('n_events_injected')
        n_removed = count_value('n_baseline_events_removed')
        nodes = row.get('affected_nodes') if isinstance(row.get('affected_nodes'), list) else []
        edges = row.get('affected_edges') if isinstance(row.get('affected_edges'), list) else []
        evidence = {
            'n_events_injected': n_generated,
            'n_baseline_events_removed': n_removed,
            'affected_node_count': len(nodes),
            'affected_edge_count': len(edges),
        }
        row['injection_success'] = bool(n_generated + n_removed + len(nodes) + len(edges) > 0)
        row['injection_effect_evidence'] = evidence
        row['injection_success_semantics'] = 'recorded injector operation has at least one non-zero generated/removed event or affected node/edge; this is application evidence, not detector effectiveness or real-world anomaly ground truth'
    return records

def install_injection_success_audit_hook() -> dict:
    """Ensure fresh benchmark runs persist explicit per-record application flags."""
    from app.research.benchmark import AnomalyBenchmark
    original = AnomalyBenchmark.run
    if getattr(original, '_v6_injection_success_audit_hook', False):
        return {'status':'already_installed'}
    def wrapped(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if isinstance(result, tuple) and len(result) >= 2 and isinstance(result[1], list):
            rows = augment_injection_success_rows(result[1])
            result = (result[0], rows, *result[2:])
        return result
    wrapped._v6_injection_success_audit_hook = True
    wrapped._v6_original = original
    AnomalyBenchmark.run = wrapped
    return {'status':'installed','target':'app.research.benchmark.AnomalyBenchmark.run','scope':'current workflow process only'}


def _load_data_and_config(config, dataset):
    from app.ingestion import ADAPTER_REGISTRY
    from app.ingestion.college_msg_adapter import CollegeMsgTemporalAdapter
    ADAPTER_REGISTRY['college_msg_public'] = CollegeMsgTemporalAdapter
    adapter = CollegeMsgTemporalAdapter(config['dataset']); adapter.load()
    events = list(adapter.iter_events()); stats = adapter.stats()
    return events, stats


def _load_family_coverage(root: Path) -> set[str]:
    from app.research.v6_development_workflow import audit_injections
    summary, _ = audit_injections(root)
    return set(summary.get('families_observed', []))


def _run_seed_suite(config: dict, seeds: list[int], max_windows: int | None, mode: str, runner_module, workflow_root: Path) -> dict:
    from app.research.robustness import ResearchSeedSuite
    before = len(getattr(runner_module, 'REPLAY_TELEMETRY', []))
    summary = ResearchSeedSuite(config, seeds).run(max_windows=max_windows, benchmark_mode='on')
    suite_root = Path(summary['artifact_root']).resolve()
    telemetry = getattr(runner_module, 'REPLAY_TELEMETRY', [])[before:]
    _json(suite_root / 'public_replay_telemetry.json', {
        'schema_version':'public_temporal_replay_telemetry_v1', 'expected_wall_clock_speedup':float(getattr(runner_module, '_v6_workflow_speedup', 10000.0)),
        'telemetry_records':telemetry, 'n_records':len(telemetry),
        'measurement_scope':'accelerated replay instrumentation in this process; not production Kafka/Flink capacity',
    })
    _json(suite_root / 'v6_workflow_run_context.json', {
        'condition':mode,'seeds_requested':seeds,'suite_id':summary.get('suite_id'),
        'n_success':summary.get('n_success'),'n_requested':summary.get('n_requested'),
        'protocol_families':list(__import__('app.research.v6_development_workflow', fromlist=['EXPECTED_INJECTION_FAMILIES']).EXPECTED_INJECTION_FAMILIES),
        'volume_preservation_condition':mode,'confirmatory_holdout_run':False,
    })
    try:
        from app.research.suite_report import write_report
        report_paths = write_report(str(suite_root), print_markdown=False)
        summary['integrated_report_paths'] = {k:str(v) for k,v in report_paths.items()}
    except Exception as exc:
        summary['integrated_report_error'] = f'{type(exc).__name__}: {exc}'
    _json(suite_root/'suite_summary.json', summary)
    return summary


def _run_pipeline_observer(config: dict, out: Path, max_windows: int | None) -> dict:
    from app.pipeline import Pipeline
    from app.research.v6_pipeline_observer import PipelineObserver
    pipeline = Pipeline(config, persist=False)
    observer = PipelineObserver(community_refresh_every=100, capture_event_rows=True, community_algorithm='louvain')
    return observer.run(pipeline, max_windows=max_windows, output_dir=out)


def _run_twin(args, dataset: Path, workflow_root: Path) -> dict:
    script = ROOT/'scripts/run_v6_collegemsg_topology_twin.py'
    cmd = [sys.executable, str(script), '--config', str(args.config), '--dataset-file', str(dataset),
           '--window-minutes', str(args.window_minutes), '--output-dir', str(workflow_root/'topology_twin_collegemsg'),
           '--bootstrap-samples', str(args.bootstrap_samples), '--bootstrap-seed', str(args.bootstrap_seed)]
    if args.max_windows is not None: cmd += ['--max-windows', str(args.max_windows)]
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    status = {'returncode':proc.returncode,'command':cmd,'stdout':proc.stdout,'stderr':proc.stderr}
    _json(workflow_root/'logs/topology_twin_command.json', status)
    report_path = workflow_root/'topology_twin_collegemsg/topology_twin_report.json'
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding='utf-8'))
        gate_path=workflow_root/'topology_twin_collegemsg/topology_twin_gate.json'
        gate=json.loads(gate_path.read_text(encoding='utf-8')) if gate_path.is_file() else {}
        return {'status':gate.get('status', report.get('skill_gate_status','inconclusive')),'report_path':str(report_path),'gate_path':str(gate_path),'confirmatory_gate_pass':False,'process_returncode':proc.returncode,'stdout':proc.stdout[-3000:],'stderr':proc.stderr[-3000:]}
    return {'status':'failed_no_twin_report','process_returncode':proc.returncode,'stdout':proc.stdout[-5000:],'stderr':proc.stderr[-5000:]}


def _run_probe(args, workflow_root: Path) -> dict:
    script=ROOT/'scripts/run_v13_lmstudio_runtime.py'
    if not script.is_file(): return {'status':'blocked_probe_script_missing'}
    trace_path=ROOT/'research_runs/lmstudio_runtime_probe_v13/trace.json'
    # Remove a stale trace before invoking the probe so a failed current call can
    # never reuse a previous runtime_verified result. The strict probe rewrites it.
    try:
        trace_path.unlink(missing_ok=True)
    except OSError as exc:
        return {'status':'probe_trace_cannot_be_cleared','error':f'{type(exc).__name__}: {exc}','trace_path':str(trace_path)}
    probe_started_utc=datetime.now(timezone.utc).isoformat()
    cmd=[sys.executable,str(script),'--model',args.lm_model,'--context-length',str(args.lm_context_length),'--load-if-needed']
    proc=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True)
    trace={}
    if trace_path.is_file():
        try: trace=json.loads(trace_path.read_text(encoding='utf-8'))
        except Exception as exc: trace={'status':'trace_unreadable','error':str(exc)}
        dest=workflow_root/'lmstudio_runtime/trace.json'; dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(json.dumps(trace,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n',encoding='utf-8')
    status={'status':trace.get('status','runtime_probe_failed' if proc.returncode else 'unknown'), 'inference_success':bool(trace.get('inference_success',False)) and bool((trace.get('response_text') or '').strip()) and trace.get('status')=='runtime_verified', 'model_id_requested':args.lm_model,'trace_path':str(workflow_root/'lmstudio_runtime/trace.json'),'latency_ms':trace.get('latency_ms'),'content_characters':len(trace.get('response_text') or ''),'returncode':proc.returncode,'probe_started_utc':probe_started_utc,'trace_fresh_for_this_invocation':bool(trace),'stdout_tail':proc.stdout[-3000:],'stderr_tail':proc.stderr[-3000:]}
    _json(workflow_root/'lmstudio_runtime/probe_status.json',status)
    return status


def _run_agentic_pilot(args, dataset: Path, workflow_root: Path, runner_module) -> dict:
    probe_path=workflow_root/'lmstudio_runtime/trace.json'
    if not probe_path.is_file(): return {'status':'blocked_runtime_probe_missing'}
    try: probe=json.loads(probe_path.read_text(encoding='utf-8'))
    except Exception: return {'status':'blocked_runtime_probe_unreadable'}
    if probe.get('status')!='runtime_verified' or not probe.get('inference_success') or not (probe.get('response_text') or '').strip():
        return {'status':'blocked_lm_studio_runtime_not_verified','model_id':args.lm_model}
    import yaml
    from app.research.orchestrator import ResearchOrchestrator
    from app.research.robustness import ResearchSeedSuite
    condition_overlay=ROOT/'research_v6_structural_family_dev_overlay.yaml'
    reference_overlay=ROOT/'research_reference_models_integrated_overlay.yaml'
    overlays=list(runner_module._default_model_overlays())+([reference_overlay] if reference_overlay.is_file() else [])+[ROOT/'research_v6_structural_family_dev_overlay.yaml',ROOT/'research_public_dataset_realtime_overlay.yaml']
    cfg=ResearchOrchestrator.load_config(Path(args.config).resolve(),overlays=overlays)
    family_doc=yaml.safe_load(condition_overlay.read_text(encoding='utf-8')) or {}
    expected=set(__import__('app.research.v6_development_workflow',fromlist=['EXPECTED_INJECTION_FAMILIES']).EXPECTED_INJECTION_FAMILIES)
    templates=[dict(x) for x in family_doc['benchmark']['injection_templates']]
    for item in templates:item['preserve_volume']=False
    cfg.setdefault('dataset',{}).update({'name':'public_collegemsg_temporal','adapter':'college_msg_public','file_path':str(dataset.resolve()),'allow_self_loops':False,'deduplicate':True})
    cfg.setdefault('stream',{})['window_minutes']=args.window_minutes
    cfg.setdefault('benchmark',{})['enabled']=True; cfg['benchmark']['injector_backend']='realistic_temporal_v3'; cfg['benchmark']['injection_templates']=templates
    cfg['benchmark'].setdefault('protocol',{}).update({'name':'balanced_recovery_isolated_family_v3','families_per_partition':3,'randomize_target_windows':True,'anomaly_families':sorted(expected)})
    pilot_protocol = cfg['benchmark']['protocol']
    _normalize_family_seed_lists(pilot_protocol, Path(args.config).resolve(), list(pilot_protocol['anomaly_families']))
    _install_family_rotation_map(pilot_protocol, list(args.agentic_seeds), len(templates))
    cfg.setdefault('run',{})['artifact_root']=str((workflow_root/'agentic_pilot').resolve()); cfg['run']['benchmark_mode']='on'; cfg['run']['max_windows']=args.max_windows
    cfg.setdefault('ai_twin',{})['enabled']=False
    cfg.setdefault('agentic',{}).update({'enabled':True,'local_only':True,'sample_size':args.agentic_sample_size,'counterfactual_check':True})
    cfg['agentic'].setdefault('lm_studio',{}).update({'enabled':True,'base_url':'http://127.0.0.1:1234','model':args.lm_model,'timeout_seconds':120,'temperature':0.0,'max_tokens':300})
    cfg.setdefault('mitigation_comparison',{}).update({'enabled':True,'require_agentic':True,'sample_size':args.agentic_sample_size})
    cfg.setdefault('collective_controller',{}).setdefault('reasoner',{})['enabled']=False
    # Save the exact config used for the pilot with the run artifacts.
    pilot_root=workflow_root/'agentic_pilot'; pilot_root.mkdir(parents=True,exist_ok=True)
    import yaml as _yaml
    (pilot_root/'effective_config.yaml').write_text(_yaml.safe_dump(cfg,sort_keys=True),encoding='utf-8')
    try:
        pilot_seeds=list(args.agentic_seeds) or [args.agentic_seed]
        summary=ResearchSeedSuite(cfg,pilot_seeds).run(max_windows=args.max_windows,benchmark_mode='on')
        result={'status':'complete' if summary.get('n_success')==len(pilot_seeds) else 'incomplete','summary':summary,'suite_root':summary.get('artifact_root'),'lm_studio_probe_status':'runtime_verified','requested_model':args.lm_model,'agentic_seeds':pilot_seeds,'test_windows_per_seed':args.agentic_sample_size,'interpretation':'matched fixed-policy versus LM-selected comparison over development seeds; synthetic counterfactual scores only, not observed policy effectiveness'}
        _json(pilot_root/'v6_agentic_pilot_summary.json',result)
        return result
    except Exception as exc:
        result={'status':'failed','error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(limit=20),'requested_model':args.lm_model}
        _json(pilot_root/'v6_agentic_pilot_summary.json',result)
        return result


def _run_cascade_simulation(events, output_root: Path) -> dict:
    """Run assumption-driven graph-copy cascade sensitivity, never causal evaluation."""
    import csv
    from collections import Counter
    edge_counts = Counter()
    node_degree = Counter()
    for event in events:
        src = str(getattr(event, 'source_node', ''))
        dst = str(getattr(event, 'target_node', ''))
        if not src or not dst or src == dst:
            continue
        edge_counts[(src, dst)] += 1
        node_degree[src] += 1
        node_degree[dst] += 1
    if not edge_counts:
        return {'status':'blocked_no_edges','causal_claim':False}
    edges_path = output_root/'cascade_simulation'/'college_msg_edges.csv'
    edges_path.parent.mkdir(parents=True, exist_ok=True)
    with edges_path.open('w', newline='', encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=['source','target'])
        writer.writeheader()
        for (src,dst),_count in sorted(edge_counts.items()): writer.writerow({'source':src,'target':dst})
    seed_nodes=[node for node,_degree in node_degree.most_common(3)]
    out_path=output_root/'cascade_simulation'/'cascade_mitigation_sensitivity.json'
    script=ROOT/'scripts/run_cascade_mitigation_simulation.py'
    if not script.is_file(): return {'status':'blocked_cascade_script_missing','edges':len(edge_counts),'seed_nodes':seed_nodes}
    cmd=[sys.executable,str(script),'--edges',str(edges_path),'--output',str(out_path),'--trials','100','--default-probability','0.1','--seed','42','--max-depth','2','--max-children','5']
    for node in seed_nodes: cmd.extend(['--seed-node',node])
    proc=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True)
    result={'status':'complete_simulation_only' if proc.returncode==0 and out_path.is_file() else 'failed','returncode':proc.returncode,'command':cmd,'edges':len(edge_counts),'nodes':len(node_degree),'seed_nodes':seed_nodes,'output_path':str(out_path),'stdout':proc.stdout[-3000:],'stderr':proc.stderr[-3000:],'real_outcome_data_used':False,'causal_claim':False,'assumption':'independent-cascade default edge activation probability 0.1; sensitivity only, not calibrated from observed cascade outcomes'}
    return result


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default='app/config/research.yaml')
    ap.add_argument('--dataset-file',default='data/public/CollegeMsg.txt.gz')
    ap.add_argument('--offline',action='store_true')
    ap.add_argument('--window-minutes',type=int,default=360)
    ap.add_argument('--speedup',type=float,default=10000.0)
    ap.add_argument('--seeds',type=_parse_seeds,default=DEFAULT_SEEDS)
    ap.add_argument('--supplemental-seeds',type=_parse_seeds,default=SUPPLEMENTAL_SEEDS)
    ap.add_argument('--max-supplemental-waves',type=int,default=3,help='Maximum additional matched seed waves to try if any family is still absent')
    ap.add_argument('--max-windows',type=int,default=None,help='Development smoke cap only; capped runs cannot establish full-suite coverage')
    ap.add_argument('--output-root',default=None)
    ap.add_argument('--source-run',default=None,help='Optional source HIGGS seed run for a controlled synthetic transfer check')
    ap.add_argument('--lm-model',default='qwen/qwen3-4b-2507')
    ap.add_argument('--lm-context-length',type=int,default=4096)
    ap.add_argument('--skip-agentic-pilot',action='store_true')
    ap.add_argument('--skip-pipeline-observer',action='store_true')
    ap.add_argument('--skip-topology-twin',action='store_true')
    ap.add_argument('--skip-representation-parity',action='store_true')
    ap.add_argument('--skip-release-build',action='store_true')
    ap.add_argument('--agentic-seed',type=int,default=1701,help='Legacy single-seed override; prefer --agentic-seeds for paired robustness')
    ap.add_argument('--agentic-seeds',type=_parse_seeds,default=[1701,1801,1901])
    ap.add_argument('--skip-cascade-simulation',action='store_true')
    ap.add_argument('--agentic-sample-size',type=int,default=8)
    ap.add_argument('--bootstrap-samples',type=int,default=2000)
    ap.add_argument('--bootstrap-seed',type=int,default=42)
    ap.add_argument('--volume-tolerance',type=float,default=0.05)
    args=ap.parse_args()

    # Defer repository imports until after argparse handles --help. This keeps
    # command discovery functional in packaging and static-audit environments.
    from app.research.v6_development_workflow import (
        EXPECTED_INJECTION_FAMILIES, verify_frozen_baseline, audit_injections,
        collect_predictions, detector_diagnostics, paired_volume_differences,
        paired_risk_proxy, summarize_counterfactual_artifacts, workflow_readiness,
    )
    from app.ingestion import ADAPTER_REGISTRY
    from app.ingestion.college_msg_adapter import CollegeMsgTemporalAdapter
    from app.research.orchestrator import ResearchOrchestrator
    from app.research.robustness import ResearchSeedSuite
    import yaml

    injection_hook_status = install_injection_success_audit_hook()
    if args.window_minutes<1: ap.error('--window-minutes must be positive')
    if args.speedup<=0: ap.error('--speedup must be positive')
    if args.agentic_sample_size<1: ap.error('--agentic-sample-size must be positive')
    if args.max_supplemental_waves < 0: ap.error('--max-supplemental-waves must be non-negative')
    config_path=Path(args.config).expanduser(); config_path=(ROOT/config_path).resolve() if not config_path.is_absolute() else config_path.resolve()
    if not config_path.is_file(): ap.error(f'Config file not found: {config_path}')
    output_root=Path(args.output_root).expanduser().resolve() if args.output_root else ROOT/'research_runs'/('v6_remaining_workflow_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    if output_root.exists() and any(output_root.iterdir()): raise SystemExit(f'Refusing to reuse non-empty output directory: {output_root}')
    output_root.mkdir(parents=True,exist_ok=True)
    preflight=verify_frozen_baseline(ROOT)
    _json(output_root/'preflight/frozen_baseline_integrity.json',preflight)
    if preflight.get('status')!='passed': raise SystemExit(f'Frozen baseline preflight failed: {preflight}')
    if 'college_msg_public' not in ADAPTER_REGISTRY:
        ADAPTER_REGISTRY['college_msg_public']=CollegeMsgTemporalAdapter

    runner_module=_import_public_runner()
    dataset_path=Path(args.dataset_file).expanduser(); dataset_path=(ROOT/dataset_path).resolve() if not dataset_path.is_absolute() else dataset_path.resolve()
    try:
        source_info=runner_module.fetch_public_dataset(dataset_path,offline=args.offline)
    except Exception as exc:
        _json(output_root/'preflight/dataset_error.json',{'status':'failed','error':f'{type(exc).__name__}: {exc}'})
        raise
    adapter=CollegeMsgTemporalAdapter({'name':'public_collegemsg_temporal','file_path':str(dataset_path),'allow_self_loops':False})
    adapter.load(); dataset_events=list(adapter.iter_events()); dataset_stats=adapter.stats()
    source_manifest={'dataset':'SNAP CollegeMsg','source_file':str(dataset_path),'bytes':dataset_path.stat().st_size,'sha256':_sha(dataset_path),'fetch_status':source_info.get('status'),'stats':dataset_stats,'native_anomaly_labels_available':False,'label_provenance':'only synthetic controlled-injection labels are available in benchmark mode','window_minutes':args.window_minutes}
    _json(output_root/'preflight/dataset_provenance.json',source_manifest)
    _json(output_root/'preflight/cli_arguments.json',{'config':str(config_path),'seeds':args.seeds,'supplemental_seeds':args.supplemental_seeds,'agentic_seeds':args.agentic_seeds,'max_windows':args.max_windows,'agentic_model':args.lm_model,'injection_success_audit_hook':injection_hook_status,'holdout_touched':False})

    cascade_result={'status':'skipped_by_user'} if args.skip_cascade_simulation else _run_cascade_simulation(dataset_events,output_root)
    _json(output_root/'cascade_simulation/cascade_simulation_command.json',cascade_result)

    # The runner swaps only the replay module's clock, preserving original event time.
    runner_module._v6_workflow_speedup=float(args.speedup)
    runner_module.install_accelerated_replay(args.speedup)
    default_overlays=[p for p in runner_module._default_model_overlays() if Path(p).is_file()]
    condition_roots={k:output_root/'conditions'/k for k in ('volume_changing','volume_preserved')}
    summary_by_condition={}
    phase_errors={}
    for mode,overlay_name,preserve in (
        ('volume_changing','research_v6_structural_family_dev_overlay.yaml',False),
        ('volume_preserved','research_v6_structural_family_volume_preserved_dev_overlay.yaml',True),
    ):
        try:
            overlay=ROOT/overlay_name
            cfg=_effective_config(config_path,default_overlays,dataset_path,args.window_minutes,condition_roots[mode]/'wave1',overlay,preserve,args,agentic=False)
            _json(output_root/f'preflight/effective_config_{mode}.json',{
                'condition':mode,'dataset':cfg['dataset'],'stream':cfg['stream'],'benchmark':cfg['benchmark'],
                'enabled_models':{k:v for k,v in cfg.get('models',{}).items() if isinstance(v,dict) and v.get('enabled',True)},
                'feature_view':cfg.get('sna_extended'),'seed_list':args.seeds,'max_windows':args.max_windows,
                'notes':'effective config projection omits unrelated keys; full YAML is recorded beside each suite'} )
            run_wave_root=condition_roots[mode]/'wave1'; run_wave_root.mkdir(parents=True,exist_ok=True)
            (run_wave_root/'effective_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=True),encoding='utf-8')
            suite_summary=_run_seed_suite(cfg,args.seeds,args.max_windows,mode,runner_module,output_root)
            summary_by_condition[mode]=[suite_summary]
        except Exception as exc:
            phase_errors[f'{mode}_primary_suite']={'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(limit=30)}
            _json(output_root/f'logs/{mode}_primary_suite_error.json',phase_errors[f'{mode}_primary_suite'])
    # Add matched supplemental seed waves while a family is still unobserved.
    # Seeds stay paired between volume conditions; the loop is bounded and every
    # wave is recorded so incomplete empirical coverage cannot look like success.
    used_seeds = set(args.seeds)
    rotation_seed_order = list(args.seeds) + list(args.supplemental_seeds)
    if len(set(rotation_seed_order)) != len(rotation_seed_order):
        ap.error('--seeds and --supplemental-seeds must be disjoint so family rotation remains auditable')
    family_rotation_offsets = {str(int(seed)): index % len(EXPECTED_INJECTION_FAMILIES) for index, seed in enumerate(rotation_seed_order)}
    rotation_cursor = len(rotation_seed_order)
    next_generated_seed = max(used_seeds | set(args.supplemental_seeds) | {3000}) + 1
    if all(mode in summary_by_condition for mode in condition_roots):
        wave_seeds = list(args.supplemental_seeds)
        for wave_index in range(args.max_supplemental_waves):
            coverage={mode:_load_family_coverage(condition_roots[mode]) for mode in condition_roots}
            if all(not (set(EXPECTED_INJECTION_FAMILIES)-fam) for fam in coverage.values()):
                break
            if not wave_seeds:
                while next_generated_seed in used_seeds: next_generated_seed += 1
                wave_seeds = list(range(next_generated_seed, next_generated_seed + 5))
                next_generated_seed += 5
            wave_seeds = [seed for seed in wave_seeds if seed not in used_seeds]
            if not wave_seeds:
                while next_generated_seed in used_seeds: next_generated_seed += 1
                wave_seeds = list(range(next_generated_seed, next_generated_seed + 5))
                next_generated_seed += 5
            used_seeds.update(wave_seeds)
            wave_rotation_offsets = {}
            for seed in wave_seeds:
                key = str(int(seed))
                if key not in family_rotation_offsets:
                    family_rotation_offsets[key] = rotation_cursor % len(EXPECTED_INJECTION_FAMILIES)
                    rotation_cursor += 1
                wave_rotation_offsets[key] = family_rotation_offsets[key]
            for mode,overlay_name,preserve in (
                ('volume_changing','research_v6_structural_family_dev_overlay.yaml',False),
                ('volume_preserved','research_v6_structural_family_volume_preserved_dev_overlay.yaml',True),
            ):
                try:
                    supplemental_root=condition_roots[mode]/f'supplemental_wave_{wave_index + 1}'
                    cfg=_effective_config(config_path,default_overlays,dataset_path,args.window_minutes,supplemental_root,ROOT/overlay_name,preserve,args,agentic=False)
                    wave_protocol = cfg.setdefault('benchmark',{}).setdefault('protocol',{})
                    wave_protocol.setdefault('_family_rotation_offset_by_seed',{}).update(wave_rotation_offsets)
                    supplemental_root.mkdir(parents=True,exist_ok=True); (supplemental_root/'effective_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=True),encoding='utf-8')
                    summary_by_condition[mode].append(_run_seed_suite(cfg,wave_seeds,args.max_windows,mode,runner_module,output_root))
                except Exception as exc:
                    phase_errors[f'{mode}_supplemental_wave_{wave_index + 1}']={'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(limit=30)}
                    _json(output_root/f'logs/{mode}_supplemental_wave_{wave_index + 1}_error.json',phase_errors[f'{mode}_supplemental_wave_{wave_index + 1}'])
            wave_seeds = []

    # End-to-end non-invasive pipeline observer on the actual public source.
    observer_result=None
    if not args.skip_pipeline_observer:
        try:
            obs_cfg=ResearchOrchestrator.load_config(config_path,overlays=default_overlays+[ROOT/'research_public_dataset_realtime_overlay.yaml',ROOT/'research_v6_extended_sna_features_overlay.yaml'])
            obs_cfg.setdefault('dataset',{}).update({'name':'public_collegemsg_temporal','adapter':'college_msg_public','file_path':str(dataset_path),'allow_self_loops':False,'deduplicate':True})
            obs_cfg.setdefault('stream',{})['window_minutes']=args.window_minutes; obs_cfg['stream']['replay_speed']='fast'
            obs_cfg.setdefault('run',{})['max_windows']=args.max_windows
            obs_cfg.setdefault('sna_extended',{}).update({'enabled':True,'include_in_model_features':True})
            obs_cfg.setdefault('agentic',{})['enabled']=False; obs_cfg.setdefault('ai_twin',{})['enabled']=False
            observer_result=_run_pipeline_observer(obs_cfg,output_root/'pipeline_observer',args.max_windows)
            _json(output_root/'pipeline_observer/pipeline_observer_summary.json',observer_result)
        except Exception as exc:
            phase_errors['pipeline_observer']={'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(limit=30)}
            _json(output_root/'logs/pipeline_observer_error.json',phase_errors['pipeline_observer'])

    # Run Twin against CollegeMsg explicitly; do not use app/config/research.yaml's default HIGGS adapter.
    twin_result=None
    if not args.skip_topology_twin:
        try:
            twin_result=_run_twin(args,dataset_path,output_root)
        except Exception as exc:
            twin_result={'status':'failed','error':f'{type(exc).__name__}: {exc}'}
            phase_errors['topology_twin']=twin_result

    parity_result=None
    if not args.skip_representation_parity:
        try:
            from scripts.run_public_representation_parity import run_parity
            parity_result=run_parity(dataset_path,output_root/'representation_parity',window_minutes=args.window_minutes,max_windows=args.max_windows)
            _json(output_root/'representation_parity/parity_report.json',parity_result)
        except Exception as exc:
            parity_result={'status':'failed','parity_passed':False,'error':f'{type(exc).__name__}: {exc}','dataset_sha256':_sha(dataset_path)}
            _json(output_root/'representation_parity/parity_report.json',parity_result)

    # Optional controlled synthetic source-to-target transfer. Labels remain synthetic.
    transfer_result={'status':'blocked_source_run_not_supplied','label_provenance':'synthetic benchmark only'}
    if args.source_run:
        source_root=Path(args.source_run).expanduser(); source_root=(ROOT/source_root).resolve() if not source_root.is_absolute() else source_root.resolve()
        try:
            from scripts.run_controlled_synthetic_generalization import run_controlled_transfer
            target_root=Path(summary_by_condition.get('volume_changing',[{}])[-1].get('artifact_root',''))
            if not target_root.is_dir(): raise FileNotFoundError(f'Cannot resolve target suite root: {target_root}')
            transfer_result=run_controlled_transfer(source_root,target_root)
        except Exception as exc:
            transfer_result={'status':'failed_or_blocked','error':f'{type(exc).__name__}: {exc}','source_run':str(source_root),'label_provenance':'synthetic benchmark only'}
    _json(output_root/'cross_dataset/controlled_synthetic_transfer.json',transfer_result)

    # Live local inference is probed before any LM-backed policy comparison.
    lm_result=None; agentic_result=None
    if not args.skip_agentic_pilot:
        try:
            lm_result=_run_probe(args,output_root)
        except Exception as exc:
            lm_result={'status':'probe_failed','error':f'{type(exc).__name__}: {exc}'}
        if lm_result.get('status')=='runtime_verified' and lm_result.get('inference_success'):
            try:
                agentic_result=_run_agentic_pilot(args,dataset_path,output_root,runner_module)
            except Exception as exc:
                agentic_result={'status':'failed','error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(limit=30)}
                _json(output_root/'agentic_pilot/v6_agentic_pilot_summary.json',agentic_result)
        else:
            agentic_result={'status':'blocked_lm_studio_probe_not_verified'}
    else:
        lm_result={'status':'skipped_by_user'}; agentic_result={'status':'skipped_by_user'}

    # Artifacts are summarized only after the corresponding development runs finish.
    audit_root=output_root/'audits'; audit_root.mkdir(parents=True,exist_ok=True)
    # Static browser/API source contract is executed as part of the single workflow.
    # This is explicitly not a substitute for live browser acceptance.
    browser_contract_result = {'status': 'blocked_browser_audit_script_missing'}
    try:
        from scripts.audit_v6_browser_static_contract import audit as audit_browser_static_contract
        browser_contract_result = audit_browser_static_contract(ROOT)
    except Exception as exc:
        browser_contract_result = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
    _json(audit_root/'browser_static_contract.json', browser_contract_result)
    from app.research.v6_development_workflow import collect_predictions, detector_diagnostics, paired_volume_differences, paired_risk_proxy, summarize_counterfactual_artifacts, audit_injections, workflow_readiness
    injection_by_condition={}
    for mode,root in condition_roots.items():
        try:
            summary,details=audit_injections(root,volume_tolerance=args.volume_tolerance,expected_preserve_volume=(mode=='volume_preserved'))
            injection_by_condition[mode]=summary
            _json(audit_root/f'injection_integrity_{mode}.json',summary)
            details.to_csv(audit_root/f'injection_integrity_detail_{mode}.csv',index=False)
        except Exception as exc:
            injection_by_condition[mode]={'status':'failed','families_observed':[],'error':f'{type(exc).__name__}: {exc}'}
    predictions, prediction_load_audit=collect_predictions(condition_roots)
    _json(audit_root/'prediction_artifact_inventory.json',prediction_load_audit)
    metrics, metrics_long, family_recall=detector_diagnostics(predictions)
    if not predictions.empty:
        predictions.to_csv(audit_root/'model_window_predictions_all_conditions.csv',index=False)
        # Preserve condition-specific predictions so synthetic risk-proxy calibration
        # summaries don't conflate the two volume protocols.
        calibration_script=ROOT/'scripts/audit_paired_risk_calibration.py'
        for condition_name in ('volume_changing','volume_preserved'):
            condition_frame=predictions[predictions['condition'].astype(str).eq(condition_name)].copy()
            if condition_frame.empty: continue
            condition_path=audit_root/f'model_window_predictions_{condition_name}.csv'
            condition_frame.to_csv(condition_path,index=False)
            condition_out=audit_root/f'risk_proxy_calibration_{condition_name}'
            if calibration_script.is_file():
                # The traditional risk score is shared by model rows in a run.
                # Collapse it to one row/window so models with missing scores do
                # not accidentally reweight the descriptive calibration proxy.
                proxy_col='traditional_rule_based_risk_score'
                if proxy_col in condition_frame and {'seed','window_id','split','label'}.issubset(condition_frame.columns):
                    risk_keys=[c for c in ('seed','window_id','split','label','temporal_role','anomaly_types') if c in condition_frame.columns]
                    risk_frame=condition_frame.groupby(risk_keys,dropna=False,as_index=False)[proxy_col].mean()
                    risk_path=audit_root/f'risk_proxy_input_{condition_name}.csv'; risk_frame.to_csv(risk_path,index=False)
                else:
                    risk_path=condition_path
                proc=subprocess.run([sys.executable,str(calibration_script),'--injected',str(risk_path),'--output-dir',str(condition_out)],cwd=ROOT,text=True,capture_output=True)
                _json(condition_out/'command_status.json',{'status':'complete_descriptive' if proc.returncode==0 else 'failed','returncode':proc.returncode,'stdout':proc.stdout[-2000:],'stderr':proc.stderr[-2000:],'input':str(risk_path),'input_rows':len(pd.read_csv(risk_path)),'independent_impact_labels_available':False})
    metrics.to_csv(audit_root/'detector_fpr_recall_by_model_seed_split_role_family.csv',index=False)
    metrics_long.to_csv(audit_root/'detector_metrics_long.csv',index=False)
    family_recall.to_csv(audit_root/'detector_recall_by_active_family.csv',index=False)
    _json(audit_root/'detector_family_metric_scope.json', detector_family_metric_scope(
        len(prediction_load_audit.get('artifacts',[])), len(predictions)
    ))
    if not metrics_long.empty:
        try:
            from app.research.v6_completion_audit import aggregate_seed_metrics
            groups=[x for x in ('model','metric','condition') if x in metrics_long]
            aggregate_seed_metrics(metrics_long,group_columns=groups,seed_column='seed',value_column='value').to_csv(audit_root/'detector_metrics_mean_sd_across_seeds.csv',index=False)
        except Exception as exc:
            _json(audit_root/'seed_metric_aggregation_error.json',{'error':f'{type(exc).__name__}: {exc}'})
    pair_df,pair_summary=paired_volume_differences(metrics_long)
    pair_df.to_csv(audit_root/'paired_volume_condition_metrics.csv',index=False); _json(audit_root/'paired_volume_condition_summary.json',pair_summary)
    risk_df,risk_summary=paired_risk_proxy(predictions)
    risk_df.to_csv(audit_root/'paired_volume_risk_proxy_deltas.csv',index=False); _json(audit_root/'paired_volume_risk_proxy_summary.json',risk_summary)
    cf_summary,cf_detail=summarize_counterfactual_artifacts(output_root)
    _json(audit_root/'counterfactual_dual_accounting_summary.json',cf_summary); cf_detail.to_csv(audit_root/'counterfactual_dual_accounting_detail.csv',index=False)

    # Verify the three explicitly named, non-paper-exact reference baselines were
    # actually registered and emitted predictions, rather than only importing.
    expected_reference_models={
        'ml.midas_edge_stream_reference',
        'gnn.tgat_temporal_reference',
        'gnn.dominant_feature_reconstruction_reference',
    }
    registration_files=[]; registered_models=set(); registration_errors=[]
    for condition_root in condition_roots.values():
        for path in sorted(condition_root.rglob('reference_model_registration.json')):
            try:
                record=json.loads(path.read_text(encoding='utf-8'))
                registered_models.update(str(x) for x in record.get('registered_for_this_run',[]))
                registration_files.append(str(path))
            except Exception as exc:
                registration_errors.append({'path':str(path),'error':f'{type(exc).__name__}: {exc}'})
    predicted_models=set(predictions['model'].dropna().astype(str)) if 'model' in predictions else set()
    reference_audit={
        'status':'complete' if expected_reference_models.issubset(registered_models) and expected_reference_models.issubset(predicted_models) else 'incomplete_or_failed',
        'expected_models':sorted(expected_reference_models),
        'registered_models_observed':sorted(registered_models & expected_reference_models),
        'prediction_models_observed':sorted(predicted_models & expected_reference_models),
        'registration_artifact_count':len(registration_files),'registration_artifacts':registration_files,
        'errors':registration_errors,
        'paper_exact':False,
        'input_protocol':'MIDAS scores event-stream edges; TGAT-/DOMINANT-inspired references use their configured feature-matrix view',
    }
    _json(audit_root/'reference_model_execution_audit.json',reference_audit)

    # FPR root-cause reports are separated by volume condition to avoid pooling
    # rows with different intervention protocols. No threshold is retuned.
    fpr_script=ROOT/'scripts/audit_detector_false_alarm_root_cause.py'
    fpr_results={}
    for condition_name in ('volume_changing','volume_preserved'):
        pred_path=audit_root/f'model_window_predictions_{condition_name}.csv'
        if pred_path.is_file() and pred_path.stat().st_size and fpr_script.is_file():
            proc=subprocess.run([sys.executable,str(fpr_script),'--predictions',str(pred_path),'--output-dir',str(audit_root/f'fpr_root_cause_{condition_name}')],cwd=ROOT,text=True,capture_output=True)
            fpr_results[condition_name]={'status':'complete_descriptive' if proc.returncode==0 else 'failed','returncode':proc.returncode,'stdout':proc.stdout[-5000:],'stderr':proc.stderr[-5000:]}
        else:
            fpr_results[condition_name]={'status':'blocked_missing_prediction_rows_or_script'}
    fpr_result={'status':'complete_descriptive' if all(v.get('status')=='complete_descriptive' for v in fpr_results.values()) and len(fpr_results)==2 else 'incomplete','conditions':fpr_results,'thresholds_changed':False}
    _json(audit_root/'fpr_root_cause_command.json',fpr_result)
    risk_proxy_calibration={}
    for condition_name in ('volume_changing','volume_preserved'):
        condition_out=audit_root/f'risk_proxy_calibration_{condition_name}'
        status_path=condition_out/'command_status.json'
        audit_path=condition_out/'risk_proxy_calibration_audit.json'
        if not status_path.is_file():
            risk_proxy_calibration[condition_name]={'status':'blocked_missing_prediction_artifact'}
            continue
        try:
            command_status=json.loads(status_path.read_text(encoding='utf-8'))
            audit_payload=json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.is_file() else None
            risk_proxy_calibration[condition_name]=risk_calibration_condition_status(command_status,audit_payload)
            risk_proxy_calibration[condition_name]['audit_path']=str(audit_path) if audit_path.is_file() else None
        except Exception as exc:
            risk_proxy_calibration[condition_name]={'status':'unreadable','error':f'{type(exc).__name__}: {exc}'}
    _json(audit_root/'risk_proxy_calibration_execution.json',{
        'status':'executed_descriptive_only' if all(v.get('status')=='complete_descriptive' for v in risk_proxy_calibration.values()) and len(risk_proxy_calibration)==2 else 'incomplete',
        'conditions':risk_proxy_calibration,'independent_impact_labels_available':False,
        'native_temporal_anomaly_labels_available':False,
    })

    # Fresh code/execution inventory; never edits the old CSV in-place.
    inventory_result={'status':'blocked_inventory_script_missing'}
    inventory_script=ROOT/'scripts/reconcile_v6_module_inventory.py'
    if inventory_script.is_file():
        inventory_cmd=[sys.executable,str(inventory_script),'--project-root',str(ROOT),'--suite-root',str(output_root/'conditions'),'--output-dir',str(audit_root/'module_inventory')]
        module_status_csv=ROOT/'temporal_sna_v6_module_status.csv'
        manifest_paths=set((json.loads((ROOT/'experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json').read_text(encoding='utf-8')).get('hashes_sha256') or {}).keys())
        if module_status_csv.is_file() and 'temporal_sna_v6_module_status.csv' not in manifest_paths:
            inventory_cmd.extend(['--update-csv',str(module_status_csv)])
        proc=subprocess.run(inventory_cmd,cwd=ROOT,text=True,capture_output=True)
        inventory_result={'status':'complete' if proc.returncode==0 else 'failed','returncode':proc.returncode,'command':inventory_cmd,'stdout':proc.stdout[-3000:],'stderr':proc.stderr[-3000:]}
    _json(audit_root/'module_inventory_command.json',inventory_result)

    # Configuration fairness inventory for ML/DL/GNN/reference models. This is
    # a configuration audit, not a proof of equal capacity or tuning effort.
    budget_result={'status':'blocked_effective_config_missing'}
    budget_script=ROOT/'scripts/run_v6_model_budget_audit.py'
    budget_config=condition_roots['volume_changing']/'wave1'/'effective_config.yaml'
    if budget_script.is_file() and budget_config.is_file():
        proc=subprocess.run([sys.executable,str(budget_script),'--config',str(budget_config),'--output-dir',str(audit_root/'model_budget')],cwd=ROOT,text=True,capture_output=True)
        budget_result={'status':'complete' if proc.returncode==0 else 'failed_or_empty','returncode':proc.returncode,'stdout':proc.stdout[-3000:],'stderr':proc.stderr[-3000:]}
    _json(audit_root/'model_budget_command.json',budget_result)
    reference_budget = {'schema_version':'v6_reference_model_config_audit_v1','models':{},'paper_exact':False,'equal_budget_claim_allowed':False}
    try:
        budget_cfg = yaml.safe_load(budget_config.read_text(encoding='utf-8')) if budget_config.is_file() else {}
        configured = (budget_cfg or {}).get('models', {}) or {}
        for name in sorted(expected_reference_models):
            model_cfg = configured.get(name) if isinstance(configured, dict) else None
            reference_budget['models'][name] = {
                'configured': isinstance(model_cfg, dict),
                'enabled': bool(model_cfg.get('enabled', False)) if isinstance(model_cfg, dict) else False,
                'family': model_cfg.get('family') if isinstance(model_cfg, dict) else None,
                'feature_view': model_cfg.get('feature_view') if isinstance(model_cfg, dict) else None,
                'input_type': model_cfg.get('input_type') if isinstance(model_cfg, dict) else None,
                'parameters': {k:model_cfg[k] for k in ('window','temperature','smoothing') if k in model_cfg} if isinstance(model_cfg, dict) else {},
                'scored_in_prediction_artifacts': name in predicted_models,
            }
        reference_budget['status'] = 'complete_configuration_inventory' if all(v['configured'] and v['enabled'] for v in reference_budget['models'].values()) else 'incomplete_configuration_inventory'
        reference_budget['warning'] = 'Configuration parity is not equal compute budget or paper-exact parity; MIDAS is event-stream, the other two are feature-matrix references.'
    except Exception as exc:
        reference_budget['status'] = 'failed'
        reference_budget['error'] = f'{type(exc).__name__}: {exc}'
    _json(audit_root/'reference_model_config_budget.json',reference_budget)

    # Build a signed-off-later protocol draft; do not freeze it or touch holdout.
    protocol_draft={
        'status':'DRAFT_NOT_FROZEN', 'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'dataset':source_manifest, 'base_config_sha256':_sha(config_path),
        'development_seeds':args.seeds, 'supplemental_seed_list':args.supplemental_seeds,
        'volume_conditions':['volume_changing','volume_preserved'],
        'injection_families':list(EXPECTED_INJECTION_FAMILIES), 'lm_studio_model_requested':args.lm_model,
        'holdout_accessed':False,
        'freeze_blockers':['review FPR root-cause output','review per-record volume preservation audit','review paired condition coverage','review Twin skill-gate report','review agentic runtime/fallback trace','complete manual browser acceptance','resolve or explicitly acknowledge independent-label blockers'],
        'instruction':'Do not run scripts/run_confirmatory_holdout.py until this draft is reviewed, frozen, and the holdout is confirmed untouched.'
    }
    _json(output_root/'confirmatory_protocol_draft.json',protocol_draft)

    # Cross-check exact baseline hashes after all runs and release construction.
    postflight=__import__('app.research.v6_development_workflow',fromlist=['verify_frozen_baseline']).verify_frozen_baseline(ROOT)
    _json(output_root/'postflight/frozen_baseline_integrity.json',postflight)
    readiness=workflow_readiness(
        injection={'families_observed':sorted(set().union(*(set(x.get('families_observed',[])) for x in injection_by_condition.values()))) if injection_by_condition else []},
        detector_rows=len(metrics),cf=cf_summary,twin=(twin_result or {}),lmstudio=(lm_result or {}),agentic_summary=(agentic_result or {}),parity=parity_result,cross_dataset=transfer_result,
    )
    readiness['phase_errors']=phase_errors
    readiness['dataset_provenance']=source_manifest
    readiness['condition_suite_summaries']={mode:[{'suite_id':x.get('suite_id'),'artifact_root':x.get('artifact_root'),'n_success':x.get('n_success'),'n_requested':x.get('n_requested')} for x in arr] for mode,arr in summary_by_condition.items()}
    readiness['injection_audit_by_condition']={k:{'status':v.get('status'),'families_observed':v.get('families_observed'),'families_missing':v.get('families_missing')} for k,v in injection_by_condition.items()}
    readiness['paired_volume_comparison']=pair_summary
    readiness['paired_risk_proxy']=risk_summary
    readiness['browser_static_contract'] = browser_contract_result
    readiness['browser_static_contract_report'] = str(audit_root/'browser_static_contract.json')
    readiness['manual_browser_acceptance_performed'] = False
    readiness['manual_browser_acceptance_status'] = 'required_manual_validation_not_claimed'
    readiness['detector_family_metric_scope']=str(audit_root/'detector_family_metric_scope.json')
    readiness['risk_proxy_calibration_execution']=str(audit_root/'risk_proxy_calibration_execution.json')
    readiness['risk_proxy_calibration_results']=risk_proxy_calibration
    readiness['false_alarm_root_cause']=fpr_result
    readiness['counterfactual_dual_accounting']=cf_summary
    readiness['reference_model_execution_audit']=reference_audit
    readiness['pipeline_observer_result']=observer_result
    readiness['cascade_sensitivity_result']=cascade_result
    readiness['module_inventory_result']=inventory_result
    readiness['model_budget_inventory_result']=budget_result
    readiness['injection_success_flag_semantics']='workflow-local hook records whether generated/removed events or affected nodes/edges provide evidence of application; it is not detector effectiveness'
    readiness['source_label_semantics']='CollegeMsg contains no native anomaly labels; all controlled benchmark labels are synthetic.'
    readiness['run_scope']={'smoke_capped':args.max_windows is not None,'max_windows':args.max_windows,'full_chronology_claim_allowed':args.max_windows is None,'confirmatory_holdout_used':False}
    readiness['holdout_touched']=False
    readiness['release_bundle']='not_built' if args.skip_release_build else 'pending'
    if not args.skip_release_build:
        release_dir=output_root/'release_artifacts'
        release_script=ROOT/'scripts/build_reproducible_release.py'
        if release_script.is_file():
            proc=subprocess.run([sys.executable,str(release_script),'--output-dir',str(release_dir),'--name','temporal_sna_framework_source_release.zip'],cwd=ROOT,text=True,capture_output=True)
            readiness['release_bundle']={'status':'built' if proc.returncode==0 else 'failed','returncode':proc.returncode,'stdout':proc.stdout[-3000:],'stderr':proc.stderr[-3000:],'note':'source-only bundle, not a pinned runtime image'}
        else: readiness['release_bundle']={'status':'blocked_script_missing'}
    else: readiness['release_bundle']={'status':'skipped_by_user'}
    # Integrity is checked again after release generation. The release builder is
    # read-only with respect to source, but the postflight is intentionally last.
    postflight=__import__('app.research.v6_development_workflow',fromlist=['verify_frozen_baseline']).verify_frozen_baseline(ROOT)
    _json(output_root/'postflight/frozen_baseline_integrity.json',postflight)
    # Final readiness status is assigned below after readiness['decision'] is computed.
    readiness['postflight_frozen_baseline']=postflight
    condition_family_coverage={mode:sorted(_load_family_coverage(root)) for mode,root in condition_roots.items()}
    condition_families_complete={mode:set(fams) >= set(EXPECTED_INJECTION_FAMILIES) for mode,fams in condition_family_coverage.items()}
    suite_execution_complete=bool(summary_by_condition) and all(
        len(summary_by_condition.get(mode, [])) > 0 and all(int(s.get('n_success',0)) == int(s.get('n_requested',-1)) for s in summary_by_condition[mode])
        for mode in condition_roots
    )
    phase_requirements={
        'both_volume_condition_suites_complete':suite_execution_complete,
        'full_uncapped_development_run':args.max_windows is None,
        'all_injection_families_observed_in_each_condition':bool(condition_families_complete) and all(condition_families_complete.values()),
        'prediction_diagnostics_available':not predictions.empty and not metrics.empty,
        'pipeline_observer_completed':bool((not args.skip_pipeline_observer) and (observer_result or {}).get('status') == 'complete'),
        'college_msg_twin_report_created':bool((not args.skip_topology_twin) and ((twin_result or {}).get('report_path') and Path((twin_result or {}).get('report_path')).is_file())),
        'representation_parity_executed':bool((not args.skip_representation_parity) and (parity_result or {}).get('status') in ('passed','complete','complete_descriptive','completed','failed_value_mismatch','failed_window_id_mismatch')),
        'lm_studio_agentic_runtime':bool((not args.skip_agentic_pilot) and ((lm_result or {}).get('status') == 'runtime_verified' and (agentic_result or {}).get('status') == 'complete')),
        'module_inventory_completed':inventory_result.get('status') == 'complete',
        'model_budget_inventory_completed':budget_result.get('status') == 'complete',
        'counterfactual_dual_accounting_available':cf_summary.get('status') == 'complete_descriptive',
        'cascade_simulation_executed':bool((not args.skip_cascade_simulation) and cascade_result.get('status') == 'complete_simulation_only'),
        'injection_record_integrity_passed_each_condition':all(injection_by_condition.get(mode,{}).get('status') == 'complete' for mode in condition_roots),
        'reference_models_registered_and_scored':reference_audit.get('status') == 'complete',
        'risk_proxy_calibration_audits_executed':all(v.get('status') == 'complete_descriptive' for v in risk_proxy_calibration.values()) and len(risk_proxy_calibration) == 2,
        'fpr_root_cause_audit_executed':fpr_result.get('status') == 'complete_descriptive',
        'paired_volume_comparison_available':pair_summary.get('status') == 'complete_descriptive',
        'frozen_baseline_intact':postflight.get('status') == 'passed',
    }
    phase_requirements['browser_static_source_contract_passed'] = browser_contract_result.get('status') == 'pass_source_contract_only'
    phase_requirements['reference_model_config_audit_completed'] = reference_budget.get('status') == 'complete_configuration_inventory'
    phase_requirements['reproducible_source_release_built'] = bool(
        (not args.skip_release_build) and ((readiness.get('release_bundle') or {}).get('status') == 'built')
    )
    agentic_trace_artifacts=[]
    agentic_suite_root=Path((agentic_result or {}).get('suite_root','')) if (agentic_result or {}).get('suite_root') else None
    if agentic_suite_root and agentic_suite_root.exists():
        agentic_trace_artifacts=[str(path) for pattern in ('agent_role_trace.csv','agent_roles_summary.json','agentic_decisions.csv','mitigation_comparison.csv') for path in agentic_suite_root.rglob(pattern)]
    phase_requirements['agent_role_and_policy_comparison_artifacts_present']=bool((not args.skip_agentic_pilot) and (agentic_result or {}).get('status')=='complete' and any('agentic_decisions.csv' in x for x in agentic_trace_artifacts) and any('mitigation_comparison.csv' in x for x in agentic_trace_artifacts))
    readiness['agent_role_and_policy_artifacts']=agentic_trace_artifacts
    readiness['condition_family_coverage']={k:{'families_observed':v,'complete':condition_families_complete.get(k,False)} for k,v in condition_family_coverage.items()}
    readiness['phase_completion_checks']=phase_requirements
    readiness['all_development_execution_phases_complete']=all(phase_requirements.values())
    readiness['confirmatory_protocol_draft']=str(output_root/'confirmatory_protocol_draft.json')
    readiness['manual_browser_acceptance_checklist']=str(ROOT/'docs/MANUAL_ACCEPTANCE_CHECKLIST.md') if (ROOT/'docs/MANUAL_ACCEPTANCE_CHECKLIST.md').is_file() else None
    readiness['decision']=('development_workflow_complete_review_required' if all(phase_requirements.values()) else 'development_workflow_incomplete_review_logs')
    if postflight.get('status')!='passed': readiness['overall_status']='failed_frozen_baseline_integrity'
    else: readiness['overall_status']=readiness['decision']
    _json(output_root/'V6_DEVELOPMENT_COMPLETION_REPORT.json',readiness)
    _json(output_root/'workflow_manifest.json',{
        'schema_version':'v6_one_go_development_workflow_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'workflow_root':str(output_root),'dataset':source_manifest,'config':str(config_path),'seeds':args.seeds,
        'supplemental_seeds':args.supplemental_seeds,'volume_conditions':['volume_changing','volume_preserved'],
        'phase_errors':phase_errors,'readiness_report':str(output_root/'V6_DEVELOPMENT_COMPLETION_REPORT.json'),
        'frozen_baseline_before':preflight,'frozen_baseline_after':postflight,
        'confirmatory_holdout_started':False,'scientific_claim':'development evidence and diagnostics only; native labels/real outcomes remain unavailable',
    })
    print(json.dumps({'status':readiness['overall_status'],'workflow_root':str(output_root),'dataset_sha256':source_manifest['sha256'],'observed_families':readiness['anomaly_families'],'detector_metric_rows':len(metrics),'counterfactual':cf_summary,'twin':twin_result,'lm_studio':lm_result,'agentic_pilot':agentic_result,'paired_volume':pair_summary,'cascade_simulation':cascade_result,'reference_models':reference_audit,'risk_proxy_calibration':risk_proxy_calibration,'phase_completion_checks':phase_requirements,'postflight_frozen_baseline':postflight.get('status'),'holdout_touched':False,'readiness_report':str(output_root/'V6_DEVELOPMENT_COMPLETION_REPORT.json')},indent=2,default=str))
    return 0 if all(phase_requirements.values()) else 2

if __name__ == '__main__': raise SystemExit(main())

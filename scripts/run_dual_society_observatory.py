#!/usr/bin/env python3
"""Run the Comparative Social Observatory on historical files or bounded live JSON feeds.

`timeline_conditioned` receives only past-only human aggregates; `isolated` is the
control; `compare` runs both arms with identical human data, timeline, model seed and
injection parameters, then writes a paired, exploratory arm-effect report.
Live HTTP feeds are captured for a bounded interval and replayed by event time. They are
not a claim of a continuously running, wall-clock streaming service.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from app.dual_society.service import run_observatory
from app.dual_society.sources import capture_live_json_endpoint


def _load_config(path):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load the observatory config") from exc
    with Path(path).expanduser().open("r",encoding="utf-8") as handle:
        obj=yaml.safe_load(handle) or {}
    return obj if isinstance(obj,dict) else {}


def _float_or_none(row, key):
    try:
        value=float(row.get(key, ""))
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _read_csv(path):
    with Path(path).open("r",encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path, rows, fields=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:
        fields=[]
        for row in rows:
            for key in row:
                if key not in fields: fields.append(key)
    if not fields: fields=["status"]
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def _source_dataset_sha256(run: dict) -> str | None:
    """Return the checksum for the dataset actually supplied to an observatory arm.

    Historical-file ingestion records ``file_sha256``; some adapters use ``sha256``;
    bounded live capture may additionally expose ``capture_sha256``. Prefer the
    checksum for the normalized input file when present, then fall back to the
    adapter's canonical or raw-capture checksum.
    """
    source = run.get("source_dataset") or {}
    for key in ("sha256", "file_sha256", "capture_sha256"):
        value = source.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None

def _capture_stimulus_csv(jsonl_path: Path, csv_path: Path, *, id_field: str, timestamp_field: str,
                          headline_field: str, topic_field: str) -> dict:
    """Convert a captured JSONL news endpoint to the exact local stimulus CSV contract."""
    rows=[]; skipped=0; seen=set()
    with jsonl_path.open("r",encoding="utf-8-sig") as handle:
        for line_no,line in enumerate(handle,1):
            if not line.strip(): continue
            try: record=json.loads(line)
            except json.JSONDecodeError: skipped+=1; continue
            if not isinstance(record,dict): skipped+=1; continue
            headline=str(record.get(headline_field) or "").strip()
            timestamp=record.get(timestamp_field)
            if not headline or timestamp in (None,""):
                skipped+=1; continue
            raw_id=record.get(id_field)
            stimulus_id=str(raw_id).strip() if raw_id not in (None,"") else hashlib.sha256(f"{timestamp}|{headline}".encode()).hexdigest()[:24]
            if stimulus_id in seen: continue
            seen.add(stimulus_id)
            rows.append({"stimulus_id":stimulus_id,"timestamp":timestamp,"headline":headline,
                         "topic":str(record.get(topic_field) or "").strip()})
    if not rows:
        raise ValueError("live stimulus capture contained no valid rows; expected stimulus ID, timestamp and headline fields")
    _write_csv(csv_path,rows,fields=["stimulus_id","timestamp","headline","topic"])
    return {"valid_stimuli":len(rows),"invalid_or_skipped_records":skipped,
            "normalized_csv_sha256":hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "normalization":"local normalized CSV; raw headline feed remains temporary unless --keep-live-capture"}


def _attach_capture_metadata(result, capture_meta, *, source_path: Path, keep_capture: bool):
    if not capture_meta: return result
    # Never store ephemeral spool paths in the durable report/database.
    manifest=json.loads(json.dumps(capture_meta))
    for part in (manifest.get("human_events"),manifest.get("stimuli")):
        if isinstance(part,dict):
            part["spool_retained"]=bool(keep_capture)
            if not keep_capture: part.pop("spool_path",None)
    result["live_source_capture"]=manifest
    source_info=dict(result.get("source_dataset") or {})
    human_part=manifest.get("human_events") or manifest.get("human_input")
    if human_part:
        source_info["source_kind"]="bounded_live_api_capture_then_timestamp_replay"
        source_info["source_endpoint_redacted"]=human_part.get("endpoint_redacted")
        source_info["raw_capture_retained"]=bool(keep_capture)
        source_info["capture_sha256"]=human_part.get("spool_sha256")
        source_info["path"]=str(source_path) if keep_capture else None
    if manifest.get("stimuli"):
        source_info["stimuli_source_kind"]="bounded_live_stimulus_capture_then_event_time_alignment"
        source_info["stimuli_endpoint_redacted"]=(manifest["stimuli"].get("endpoint_redacted"))
        source_info["stimuli_capture_sha256"]=(manifest["stimuli"].get("spool_sha256"))
    result["source_dataset"]=source_info
    run_dir=Path(result["run_dir"])
    (run_dir/"live_source_capture.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    report_path=run_dir/"run_summary.json"
    report=json.loads(report_path.read_text(encoding="utf-8"))
    report["live_source_capture"]=manifest; report["source_dataset"]=source_info
    report_path.write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    import sqlite3
    with sqlite3.connect(run_dir/"dual_society.sqlite3") as db:
        db.execute("INSERT OR REPLACE INTO run_metadata(key,value_json) VALUES(?,?)",("source_dataset",json.dumps(source_info,sort_keys=True,default=str)))
        db.execute("INSERT OR REPLACE INTO run_metadata(key,value_json) VALUES(?,?)",("live_source_capture",json.dumps(manifest,sort_keys=True,default=str)))
        db.commit()
    return result


def _compare_condition_arms(output_root: Path, isolated: dict, conditioned: dict, *, bootstrap_samples: int, seed: int) -> dict:
    """Write paired treatment/control comparisons; no refitting and no causal claim."""
    from app.dual_society.metrics import paired_block_bootstrap_ci
    import sqlite3
    isolated_dir=Path(isolated["run_dir"]); conditioned_dir=Path(conditioned["run_dir"])
    h0={int(r["window_id"]):r for r in _read_csv(isolated_dir/"human_metrics.csv")}
    h1={int(r["window_id"]):r for r in _read_csv(conditioned_dir/"human_metrics.csv")}
    a0={int(r["window_id"]):r for r in _read_csv(isolated_dir/"ai_metrics.csv")}
    a1={int(r["window_id"]):r for r in _read_csv(conditioned_dir/"ai_metrics.csv")}
    common=sorted(set(h0)&set(h1)&set(a0)&set(a1))
    metrics=["event_count","active_nodes","active_edges","communication_density","communication_reciprocity",
             "communication_pagerank_gini","communication_clustering","communication_modularity","negative_ratio","sentiment_mean"]
    rows=[]; human_identical=True; family_identical=True; per_metric={}
    sentiment_allowed=(isolated.get("stimulus_provenance",{}).get("alignment_level")=="record_linked_ids_present_same_window" and
                       conditioned.get("stimulus_provenance",{}).get("alignment_level")=="record_linked_ids_present_same_window")
    for wid in common:
        row={"window_id":wid,"window_start_utc":h0[wid].get("window_start_utc"),"window_end_utc":h0[wid].get("window_end_utc")}
        f0=str(a0[wid].get("injection_family") or "")
        f1=str(a1[wid].get("injection_family") or "")
        if f0!=f1: family_identical=False
        row["injection_family_isolated"]=f0 or None; row["injection_family_timeline_conditioned"]=f1 or None
        row["injection_schedule_matches"]=(f0==f1)
        for metric in metrics:
            hv0=_float_or_none(h0[wid],metric); hv1=_float_or_none(h1[wid],metric)
            i=_float_or_none(a0[wid],metric); c=_float_or_none(a1[wid],metric)
            if hv0 is None and hv1 is None: heq=True
            elif hv0 is None or hv1 is None: heq=False
            else: heq=math.isclose(hv0,hv1,rel_tol=1e-10,abs_tol=1e-12)
            human_identical=human_identical and heq
            row[f"human_{metric}"]=hv0
            row[f"ai_isolated_{metric}"]=i; row[f"ai_timeline_conditioned_{metric}"]=c
            row[f"ai_minus_human_isolated_{metric}"]=(i-hv0) if i is not None and hv0 is not None else None
            row[f"ai_minus_human_timeline_conditioned_{metric}"]=(c-hv1) if c is not None and hv1 is not None else None
            row[f"timeline_conditioned_minus_isolated_{metric}"]=(c-i) if c is not None and i is not None else None
        rows.append(row)
    # Treat sentiment as unavailable for cross-society interpretation unless record-linked stimuli match.
    effects=[]
    for metric in metrics:
        if metric in {"negative_ratio","sentiment_mean"} and not sentiment_allowed:
            per_metric[metric]={"status":"blocked_not_record_linked","n":0,"mean":None,"ci95_low":None,"ci95_high":None,
                                "interpretation":"text comparison requires exact shared record-linked stimulus IDs in both arms"}
            continue
        values=[r.get(f"timeline_conditioned_minus_isolated_{metric}") for r in rows]
        values=[float(v) for v in values if isinstance(v,(int,float)) and math.isfinite(float(v))]
        stat=paired_block_bootstrap_ci(values,replicates=int(bootstrap_samples),seed=int(seed)+len(per_metric)*101)
        stat.update({"metric":metric,"difference_definition":"timeline_conditioned AI minus isolated AI, paired by same replay window",
                     "interpretation":"exploratory within-AI treatment/control association; not evidence of real-world causal effects"})
        per_metric[metric]=stat
    _write_csv(output_root/"condition_arm_comparison.csv",rows)
    source_hash_isolated = _source_dataset_sha256(isolated)
    source_hash_conditioned = _source_dataset_sha256(conditioned)
    source_hashes_match=bool(source_hash_isolated and source_hash_isolated==source_hash_conditioned)
    comparison_valid=bool(human_identical and family_identical and source_hashes_match and len(common)>=10)
    summary={"schema_version":"dual_society_condition_arm_comparison_v1.5.1","status":"COMPLETED_REVIEW_REQUIRED" if comparison_valid else "BLOCKED_PAIRED_CONTROL_INTEGRITY_CHECK",
        "conditioning_modes":["isolated","timeline_conditioned"],"run_ids":{"isolated":isolated["run_id"],"timeline_conditioned":conditioned["run_id"]},
        "run_dirs":{"isolated":str(isolated_dir),"timeline_conditioned":str(conditioned_dir)},
        "n_common_windows":len(common),"n_human_windows_isolated":len(h0),"n_human_windows_conditioned":len(h1),
        "human_metrics_identical_across_arms":human_identical,"controlled_injection_schedule_identical":family_identical,
        "source_dataset_hashes_match":source_hashes_match,
        "source_dataset_sha256_isolated":source_hash_isolated,
        "source_dataset_sha256_timeline_conditioned":source_hash_conditioned,
        "stimulus_alignment_isolated":isolated.get("stimulus_provenance",{}).get("alignment_level"),
        "stimulus_alignment_timeline_conditioned":conditioned.get("stimulus_provenance",{}).get("alignment_level"),
        "text_metrics_available_for_cross_society_comparison":sentiment_allowed,"paired_condition_effects":per_metric,
        "artifacts":{"window_level_comparison":"condition_arm_comparison.csv"},
        "interpretation":"The isolated arm receives shared stimuli and AI state only. The timeline-conditioned arm additionally receives causally prior human aggregate context. Human data, the random seed and injection schedule are held constant; the two AI arms differ by the designed context treatment. Treat estimates as exploratory and block-bootstrap across consecutive windows.",
        "limitations":["This is deterministic historical event-time replay, not a continuously running wall-clock stream.",
            "AI society never receives human identities, edges, human event rows or raw human text.",
            "Human structural anomalies still require independent blinded labels.",
            "Controlled AI injections do not establish native human anomaly ground truth.",
            "Counterfactual mitigation does not establish observed causal harm reduction.",
            "Cross-society sentiment remains blocked unless exact stimulus IDs and text records are linked in both societies."],
        "confirmatory_holdout_touched":False}
    if not human_identical: summary["warnings"]=["Human structural metrics were not identical between condition arms; inspect source preprocessing and run metadata before interpreting treatment effects."]
    else: summary["warnings"]=[]
    (output_root/"condition_arm_comparison.json").write_text(json.dumps(summary,indent=2,default=str),encoding="utf-8")
    # Root pointer lets the dashboard safely select the conditioned run and find the nested arm directory.
    pointer={"run_id":conditioned["run_id"],"run_dir":str(conditioned_dir),"condition_comparison_path":str(output_root/"condition_arm_comparison.json"),
             "run_mode":"paired_conditioning_comparison","updated_at_utc":datetime.now(timezone.utc).isoformat()}
    (output_root/"latest.json").write_text(json.dumps(pointer,indent=2),encoding="utf-8")
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='config/research_dual_society_observatory.yaml',help='Config is actually read; CLI flags override configured values.')
    p.add_argument('--human-data',default=None,help='Local historical human interaction file (.csv/.tsv/.jsonl/.gz/SNAP).')
    p.add_argument('--live-endpoint',default=None,help='Optional HTTPS human-event JSON feed; captured for a bounded interval then replayed by event timestamp.')
    p.add_argument('--live-duration-seconds',type=float,default=0.0)
    p.add_argument('--live-poll-interval-seconds',type=float,default=5.0)
    p.add_argument('--live-max-events',type=int,default=10000)
    p.add_argument('--live-timeout-seconds',type=float,default=15.0)
    p.add_argument('--live-events-path',default='events',help='Dotted JSON path for returned list, e.g. data.items.')
    p.add_argument('--live-id-field',default='id'); p.add_argument('--live-timestamp-field',default='timestamp')
    p.add_argument('--live-cursor-field',default='next_cursor'); p.add_argument('--live-cursor-param',default='')
    p.add_argument('--live-since-param',default='since'); p.add_argument('--live-since',default=None)
    p.add_argument('--live-token-env',default='OBSERVATORY_API_TOKEN',help='Environment variable containing optional Bearer token; token is never written to artifacts.')
    p.add_argument('--keep-live-capture',action='store_true',help='Retain raw bounded API capture JSONL under output_root/captures. Default deletes capture files after ingestion.')
    p.add_argument('--live-stimuli-endpoint',default=None,help='Optional separate JSON endpoint for headline/stimulus records; feed records need ID, timestamp, headline and optional topic.')
    p.add_argument('--live-stimuli-duration-seconds',type=float,default=None)
    p.add_argument('--live-stimuli-poll-interval-seconds',type=float,default=None)
    p.add_argument('--live-stimuli-max-events',type=int,default=5000)
    p.add_argument('--live-stimuli-events-path',default='events')
    p.add_argument('--live-stimuli-id-field',default='stimulus_id')
    p.add_argument('--live-stimuli-timestamp-field',default='timestamp')
    p.add_argument('--live-stimuli-headline-field',default='headline')
    p.add_argument('--live-stimuli-topic-field',default='topic')
    p.add_argument('--output-root',default='research_runs/comparative_social_observatory')
    p.add_argument('--format',default=None,choices=['auto','csv','tsv','jsonl','snap','whitespace','edge_list','comments'])
    p.add_argument('--source-column',default='source'); p.add_argument('--target-column',default='target'); p.add_argument('--timestamp-column',default='timestamp')
    p.add_argument('--interaction-type-column',default='interaction_type'); p.add_argument('--no-interaction-type-column',action='store_true')
    p.add_argument('--text-column',default='text'); p.add_argument('--no-text-column',action='store_true')
    p.add_argument('--stimulus-id-column',default='stimulus_id'); p.add_argument('--no-stimulus-id-column',action='store_true')
    p.add_argument('--topic-column',default='topic'); p.add_argument('--no-topic-column',action='store_true')
    p.add_argument('--author-column',default='author_id'); p.add_argument('--comment-id-column',default='comment_id')
    p.add_argument('--parent-id-column',default='parent_id'); p.add_argument('--thread-id-column',default='thread_id')
    p.add_argument('--timestamp-unit',default='auto',choices=['auto','s','ms','iso'])
    p.add_argument('--retain-human-text',action='store_true',help='Store raw human comment text. Off by default.')
    p.add_argument('--stimuli-file',default=None)
    p.add_argument('--stimulus-timestamp-column',default='timestamp'); p.add_argument('--stimulus-headline-column',default='headline')
    p.add_argument('--stimulus-id-file-column',default='stimulus_id'); p.add_argument('--stimulus-topic-column',default='topic')
    p.add_argument('--window-minutes',type=int,default=None); p.add_argument('--seed',type=int,default=1701)
    p.add_argument('--agents',type=int,default=None); p.add_argument('--events-per-window',type=int,default=None)
    p.add_argument('--max-spawned-agents',type=int,default=None); p.add_argument('--spawn-every-windows',type=int,default=None)
    p.add_argument('--injections-per-family',type=int,default=None); p.add_argument('--divergence-threshold',type=float,default=None)
    p.add_argument('--internal-z-threshold',type=float,default=None); p.add_argument('--warmup-windows',type=int,default=None)
    p.add_argument('--bootstrap-samples',type=int,default=None); p.add_argument('--annotation-sample-size',type=int,default=100)
    p.add_argument('--conditioning-mode',choices=['isolated','timeline_conditioned','compare'],default=None,
                   help='compare runs isolated and past-only timeline-conditioned arms on identical input, seed and injection schedule.')
    p.add_argument('--context-window-hours',type=float,default=None)
    p.add_argument('--lm-model',default=None,help='Optional local LM Studio chat model ID; sampled text only.')
    p.add_argument('--no-lm-studio',action='store_true'); p.add_argument('--lm-base-url',default=None); p.add_argument('--lm-every-n-windows',type=int,default=None)
    args=p.parse_args(argv)
    config_path=Path(args.config).expanduser() if args.config else None
    if config_path is not None and not config_path.is_absolute(): config_path=ROOT/config_path
    config=_load_config(config_path) if config_path else {}
    human_cfg=config.get('human_replay',{}) or {}; ai_cfg=config.get('ai_society',{}) or {}; cmp_cfg=config.get('comparison',{}) or {}
    if bool(args.human_data)==bool(args.live_endpoint): p.error('supply exactly one of --human-data or --live-endpoint')
    if args.live_endpoint and args.live_duration_seconds<=0: p.error('--live-endpoint requires --live-duration-seconds > 0')
    if args.live_stimuli_endpoint and not args.stimuli_file and not (args.live_endpoint or args.human_data): p.error('live stimulus endpoint requires a human data source too')
    if args.live_stimuli_endpoint and args.live_stimuli_duration_seconds is not None and args.live_stimuli_duration_seconds<=0: p.error('--live-stimuli-duration-seconds must be > 0')
    fmt=args.format or human_cfg.get('default_format','auto')
    window_minutes=args.window_minutes if args.window_minutes is not None else int(human_cfg.get('default_window_minutes',360))
    agents=args.agents if args.agents is not None else int(ai_cfg.get('initial_agents',80))
    events_per_window=args.events_per_window if args.events_per_window is not None else ai_cfg.get('events_per_window',agents)
    max_spawned=args.max_spawned_agents if args.max_spawned_agents is not None else int(ai_cfg.get('max_spawned_agents',20))
    spawn_every=args.spawn_every_windows if args.spawn_every_windows is not None else int(ai_cfg.get('spawn_every_windows',36))
    injections=args.injections_per_family if args.injections_per_family is not None else int(ai_cfg.get('default_injections_per_family',1))
    divergence=args.divergence_threshold if args.divergence_threshold is not None else float(cmp_cfg.get('divergence_z_threshold',2.0))
    internal_z=args.internal_z_threshold if args.internal_z_threshold is not None else 3.0
    warmup=args.warmup_windows if args.warmup_windows is not None else int(cmp_cfg.get('divergence_warmup_windows',5))
    bootstrap=args.bootstrap_samples if args.bootstrap_samples is not None else int(cmp_cfg.get('bootstrap_samples',2000))
    condition=args.conditioning_mode or str(ai_cfg.get('conditioning_mode','timeline_conditioned'))
    context_hours=args.context_window_hours if args.context_window_hours is not None else float(ai_cfg.get('human_context_window_hours',6.0))
    lm_model=None if args.no_lm_studio else (args.lm_model or (ai_cfg.get('default_lm_studio_model') if ai_cfg.get('lm_studio_enabled_by_default',False) else None))
    lm_base=args.lm_base_url or ai_cfg.get('default_lm_studio_base_url','http://127.0.0.1:1234')
    lm_every=args.lm_every_n_windows if args.lm_every_n_windows is not None else int(ai_cfg.get('llm_every_n_windows',12))
    human_data=args.human_data; stimuli_file=args.stimuli_file; capture_manifest={}; ephemeral_paths=[]
    output_root=Path(args.output_root).expanduser().resolve(); output_root.mkdir(parents=True,exist_ok=True)
    captures_dir=output_root/'captures'; capture_timestamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    def make_spool(prefix,suffix):
        if args.keep_live_capture:
            captures_dir.mkdir(parents=True,exist_ok=True)
            return captures_dir/f'{prefix}_{capture_timestamp}{suffix}'
        fd,name=tempfile.mkstemp(prefix=prefix,suffix=suffix); os.close(fd); path=Path(name); ephemeral_paths.append(path); return path
    try:
        if args.live_endpoint:
            human_spool=make_spool('human_event_capture','.jsonl')
            hmeta=capture_live_json_endpoint(args.live_endpoint,human_spool,duration_seconds=args.live_duration_seconds,
                poll_interval_seconds=args.live_poll_interval_seconds,max_events=args.live_max_events,timeout_seconds=args.live_timeout_seconds,
                events_path=args.live_events_path,id_field=args.live_id_field,timestamp_field=args.live_timestamp_field,
                cursor_field=args.live_cursor_field,cursor_param=args.live_cursor_param,since_param=args.live_since_param,
                token_env=args.live_token_env,initial_since=args.live_since)
            capture_manifest['human_events']=hmeta; human_data=str(human_spool)
        if args.live_stimuli_endpoint:
            sm_duration=args.live_stimuli_duration_seconds if args.live_stimuli_duration_seconds is not None else (args.live_duration_seconds if args.live_endpoint else 30.0)
            sm_interval=args.live_stimuli_poll_interval_seconds if args.live_stimuli_poll_interval_seconds is not None else args.live_poll_interval_seconds
            raw_stimulus_spool=make_spool('stimulus_capture','.jsonl')
            smeta=capture_live_json_endpoint(args.live_stimuli_endpoint,raw_stimulus_spool,duration_seconds=sm_duration,
                poll_interval_seconds=sm_interval,max_events=args.live_stimuli_max_events,timeout_seconds=args.live_timeout_seconds,
                events_path=args.live_stimuli_events_path,id_field=args.live_stimuli_id_field,timestamp_field=args.live_stimuli_timestamp_field,
                cursor_field=args.live_cursor_field,cursor_param=args.live_cursor_param,since_param=args.live_since_param,
                token_env=args.live_token_env,initial_since=args.live_since)
            normalized_stimuli=make_spool('stimuli_normalized','.csv')
            smeta['normalization']=_capture_stimulus_csv(raw_stimulus_spool,normalized_stimuli,id_field=args.live_stimuli_id_field,
                    timestamp_field=args.live_stimuli_timestamp_field,headline_field=args.live_stimuli_headline_field,topic_field=args.live_stimuli_topic_field)
            capture_manifest['stimuli']=smeta; stimuli_file=str(normalized_stimuli)
            if not args.keep_live_capture and raw_stimulus_spool.exists(): raw_stimulus_spool.unlink()
            if args.keep_live_capture: smeta['normalized_csv_path']=str(normalized_stimuli)
        modes=['isolated','timeline_conditioned'] if condition=='compare' else [condition]
        # One fresh in-memory salt is shared only within this paired comparison.
        # It is not persisted; separate compare runs use unrelated pseudonyms.
        paired_human_pseudonym_salt = os.urandom(32) if condition == "compare" else None
        arm_results={}
        for mode in modes:
            arm_root=(output_root/'condition_arms'/mode) if condition=='compare' else output_root
            result=run_observatory(human_data=human_data,output_root=arm_root,fmt=fmt,source_col=args.source_column,target_col=args.target_column,timestamp_col=args.timestamp_column,
                type_col=None if args.no_interaction_type_column else args.interaction_type_column,
                text_col=None if args.no_text_column else args.text_column,stimulus_col=None if args.no_stimulus_id_column else args.stimulus_id_column,
                topic_col=None if args.no_topic_column else args.topic_column,timestamp_unit=args.timestamp_unit,store_human_text=args.retain_human_text,
                author_col=args.author_column,comment_id_col=args.comment_id_column,parent_id_col=args.parent_id_column,thread_id_col=args.thread_id_column,pseudonym_salt=paired_human_pseudonym_salt,
                stimuli_file=stimuli_file,stimulus_timestamp_col=args.stimulus_timestamp_column,stimulus_headline_col=args.stimulus_headline_column,
                stimulus_id_col=args.stimulus_id_file_column,stimulus_topic_col=args.stimulus_topic_column,window_minutes=window_minutes,
                seed=args.seed,agents=agents,events_per_window=int(events_per_window),max_spawned_agents=max_spawned,spawn_every_windows=spawn_every,
                injections_per_family=injections,divergence_threshold=divergence,internal_z_threshold=internal_z,
                warmup_windows=warmup,bootstrap_samples=bootstrap,annotation_sample_size=args.annotation_sample_size,lm_model=lm_model,lm_base_url=lm_base,
                llm_every_n_windows=lm_every,conditioning_mode=mode,context_window_hours=context_hours)
            result=_attach_capture_metadata(result,capture_manifest,source_path=Path(human_data) if human_data else Path('/nonexistent'),keep_capture=args.keep_live_capture)
            arm_results[mode]=result
        if condition=='compare':
            comparison=_compare_condition_arms(output_root,arm_results['isolated'],arm_results['timeline_conditioned'],bootstrap_samples=bootstrap,seed=args.seed)
            if not args.keep_live_capture:
                for part in capture_manifest.values():
                    if isinstance(part,dict): part.pop("spool_path",None)
            print(json.dumps({"status":comparison["status"],"run_mode":"paired_conditioning_comparison","output_root":str(output_root),
                "arm_results":{mode:{"run_id":v["run_id"],"run_dir":v["run_dir"],"counts":v["counts"],"stimulus_alignment":v["stimulus_provenance"]["alignment_level"]} for mode,v in arm_results.items()},
                "comparison":comparison,"live_source_capture":capture_manifest},indent=2,default=str))
        else:
            result=arm_results[condition]
            if not args.keep_live_capture:
                for part in capture_manifest.values():
                    if isinstance(part,dict): part.pop("spool_path",None)
            print(json.dumps({"status":result['status'],"run_id":result['run_id'],"run_dir":result['run_dir'],"counts":result['counts'],
                "conditioning_mode":condition,"stimulus_alignment":result['stimulus_provenance']['alignment_level'],
                "paired_statistics":result['paired_statistics'],"controlled_injection_evaluation":result['controlled_injection_evaluation'],
                "status_summary":result['status_summary'],"live_source_capture":capture_manifest or None,"limitations":result['limitations']},indent=2,default=str))
        return 0
    finally:
        for path in ephemeral_paths:
            if path.exists(): path.unlink()

if __name__=='__main__': raise SystemExit(main())

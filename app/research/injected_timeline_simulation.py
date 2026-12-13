"""Shared production-pipeline simulation for historical plus injected anomalies.

Ground-truth labels are written to a sidecar and are never supplied to detection,
risk, agent, or mitigation modules. The Pipeline implementation itself is reused.
"""
from __future__ import annotations

import csv
import json
import logging
import uuid
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

import yaml
from pydantic import BaseModel, Field

from app.core.schema import CanonicalEvent
from app.ingestion import get_adapter
from app.research.benchmark_plan import estimate_window_count
from experiments.realistic_injector import RealisticTemporalInjector, record_to_dict
from experiments.injector import InjectionSpec
from experiments.severity import get_severity_params

logger = logging.getLogger(__name__)

class InjectedSimulationStartRequest(BaseModel):
    max_events: int = Field(default=150_000, ge=10_000, le=250_000)
    max_windows: int = Field(default=160, ge=64, le=672)
    seed: int = Field(default=1701, ge=0, le=2**31 - 1)
    severity: Literal["low", "medium", "high"] = "medium"
    preserve_volume: bool = False
    families: list[str] | None = None


SIMULATION_FAMILIES = [
    ("NODE_ACTIVITY_BURST", None),
    ("EDGE_BURST", None),
    ("COORDINATED_GROUP", None),
    ("COMMUNITY_PERTURBATION", "sparsify"),
    ("TEMPORAL_DRIFT", None),
    ("NETWORK_STRUCTURAL_CHANGE", "fragmentation"),
]


INJECTED_SIMULATION_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Temporal SNA — Injected Timeline Simulation</title>
<style>
:root{color-scheme:dark;--bg:#0b0f16;--card:#151d2c;--line:#293449;--text:#e8edf7;--muted:#a6b0c3;--accent:#7d9cff;--ok:#67d5a4;--warn:#f3c969;--bad:#ff7c89}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1250px;margin:0 auto;padding:24px}h1{margin:0 0 8px}p,.muted{color:var(--muted)}a{color:var(--accent)}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:16px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}.row{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}label{display:block;color:var(--muted);margin:10px 0 5px}input,select{width:100%;padding:9px;border:1px solid var(--line);border-radius:7px;background:#0d1421;color:var(--text)}button{padding:9px 12px;margin:10px 6px 0 0;border:1px solid var(--line);border-radius:7px;background:#24324b;color:var(--text);cursor:pointer}button:disabled{opacity:.45;cursor:default}.status{font-weight:700}.green{color:var(--ok)}.yellow{color:var(--warn)}.red{color:var(--bad)}pre{white-space:pre-wrap;word-break:break-word;background:#070b12;border-radius:8px;padding:12px;max-height:260px;overflow:auto}table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;border-bottom:1px solid var(--line);padding:8px;vertical-align:top}th{position:sticky;top:0;background:var(--card)}.table-wrap{overflow:auto;max-height:460px}.pill{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:3px 8px;margin:2px}.small{font-size:12px;color:var(--muted)}
</style></head><body><main>
<div class="row"><div><h1>Injected Timeline Simulation</h1><p>Historical Twitter interaction timeline → synthetic incident episodes → traditional detection, risk and simulated mitigation.</p></div><a href="/">← Dashboard selector</a></div>
<section class="card"><h2>Scenario settings</h2><p class="muted">Runs on a separate SQLite database. Ground truth is saved separately and attached to the UI only after a pipeline window has been processed; detector, risk, agent and mitigation inputs never receive the labels.</p>
<form id="form"><div class="grid"><div><label for="events">Maximum historical events</label><input id="events" type="number" min="10000" max="250000" value="150000" required></div><div><label for="windows">Maximum replay windows</label><input id="windows" type="number" min="64" max="672" value="160" required></div><div><label for="severity">Episode severity</label><select id="severity"><option>low</option><option selected>medium</option><option>high</option></select></div><div><label for="seed">Deterministic scenario seed</label><input id="seed" type="number" value="1701" required></div></div><label><input id="preserve" type="checkbox" style="width:auto"> Use volume-preserving variants where supported</label><button id="launch" type="submit">Launch injected simulation</button><span id="message" role="status" class="muted"></span></form></section>
<section class="card"><div class="row"><h2>Live simulation</h2><span id="state" class="status">IDLE</span></div><div class="row"><span id="runid" class="small">No simulation selected</span><div><button id="pause">Pause</button><button id="resume">Resume</button><button id="stop">Stop</button><button id="refresh">Refresh status</button></div></div><pre id="summary">Launch a scenario to stream the historical timeline through the production Pipeline.</pre><div id="artifacts" class="small"></div></section>
<section class="card"><h2>Window timeline</h2><p class="muted">Ground-truth episode annotations are shown beside, not supplied to, the detector output.</p><div class="table-wrap"><table><thead><tr><th>Window</th><th>Events</th><th>Injected ground truth</th><th>Traditional detector</th><th>Risk</th><th>Decision</th><th>Simulated mitigation</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section class="card"><h2>WebSocket / status log</h2><pre id="log">Connecting to /ws…</pre></section>
</main><script>
const $=id=>document.getElementById(id);let simulationId=null;let ws=null;let lastLog=[];function esc(v){return String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}function log(s){lastLog.push(new Date().toLocaleTimeString()+' '+s);lastLog=lastLog.slice(-100);$('log').textContent=lastLog.join('\n');$('log').scrollTop=$('log').scrollHeight}function setState(s){$('state').textContent=s;$('state').className='status '+(s==='COMPLETED'||s==='FINISHED'?'green':(['FAILED','STOPPED'].includes(s)?'red':'yellow'))}function renderWindow(p){const gt=p.injected_simulation||{};const e=p.anomaly_event||{};const r=p.risk||{};const d=p.decision||{};const m=p.mitigation||{};const votes=(e.details||{}).per_detector||{};const readyVotes=Object.values(votes).filter(v=>v&&v.ready);const flag=readyVotes.length?readyVotes.some(v=>!!v.is_anomaly):null;const cf=!!m.cf_evaluated;const interventionAccepted=cf&&m.accepted===true&&(d.action||m.action)!=='NO_ACTION';const tr=document.createElement('tr');tr.innerHTML='<td>'+esc(p.window_id)+'</td><td>'+esc(p.window_event_count)+'</td><td>'+((gt.ground_truth_positive)?'<span class="pill red">INJECTED</span> ':'<span class="pill">clean</span>')+esc((gt.anomaly_types||[]).join(', '))+'</td><td>score='+esc(e.score??e.anomaly_score)+'; flagged='+esc(flag===null?'warm-up':flag)+'</td><td>'+esc(r.risk_level)+' / '+esc(r.risk_score??r.score)+'</td><td>'+esc(d.action)+'</td><td>evaluated='+esc(cf)+'; accepted='+esc(interventionAccepted)+'</td>'; $('rows').prepend(tr);while($('rows').children.length>240)$('rows').lastChild.remove()}function connect(){const proto=location.protocol==='https:'?'wss:':'ws:';ws=new WebSocket(proto+'//'+location.host+'/ws');ws.onopen=()=>log('WebSocket connected');ws.onclose=()=>{log('WebSocket closed; reload page to reconnect');};ws.onerror=()=>log('WebSocket error');ws.onmessage=e=>{let p;try{p=JSON.parse(e.data)}catch{return}if(p.type==='replay_status'){setState(p.state||'UNKNOWN');return}if(p.type==='run_started'){setState('RUNNING');log('Replay started: '+(p.run_id||''));return}if(p.type==='window_result'&&p.injected_simulation){renderWindow(p);return}if(p.type==='run_finished'){setState(p.state||'FINISHED');log('Replay finished: '+p.state);refreshStatus();return}if(p.type==='injected_simulation_complete'){setState(p.status||'COMPLETED');$('summary').textContent=JSON.stringify(p.summary||p,null,2);log('Simulation outputs written.');refreshStatus();return}if(p.type==='error'){setState('FAILED');log('ERROR '+(p.stage||'')+': '+(p.message||''));return}}}async function api(url,opts={}){const r=await fetch(url,{headers:{'Content-Type':'application/json'},...opts});const t=await r.text();let v;try{v=JSON.parse(t)}catch{v={detail:t}}if(!r.ok)throw new Error(v.detail||('HTTP '+r.status));return v}async function refreshStatus(){if(!simulationId)return;try{const s=await api('/api/simulation/injected/'+encodeURIComponent(simulationId));setState(s.status||'UNKNOWN');$('summary').textContent=JSON.stringify(s.summary||s,null,2);if(s.artifacts&&s.artifacts.length)$('artifacts').textContent='Artifacts: '+s.artifacts.map(x=>x.path).join(' · ');else if(s.artifact_dir)$('artifacts').textContent='Artifacts: '+s.artifact_dir;}catch(e){log('Status check: '+e.message)}}$('form').addEventListener('submit',async e=>{e.preventDefault();$('launch').disabled=true;$('message').textContent='Preparing scenario…';$('rows').textContent='';try{const s=await api('/api/simulation/injected/start',{method:'POST',body:JSON.stringify({max_events:Number($('events').value),max_windows:Number($('windows').value),severity:$('severity').value,seed:Number($('seed').value),preserve_volume:$('preserve').checked})});simulationId=s.simulation_id;$('runid').textContent='Simulation '+simulationId;$('message').textContent='Queued';setState(s.state||'QUEUED');$('summary').textContent=JSON.stringify(s,null,2);log('Submitted simulation '+simulationId);await refreshStatus()}catch(err){$('message').textContent=err.message;log('Launch failed: '+err.message)}finally{$('launch').disabled=false}});async function control(name){try{const x=await api('/api/replay/'+name,{method:'POST',body:'{}'});setState(x.state||name.toUpperCase());log(name+': '+JSON.stringify(x))}catch(e){log(name+' rejected: '+e.message)}}$('pause').onclick=()=>control('pause');$('resume').onclick=()=>control('resume');$('stop').onclick=()=>control('stop');$('refresh').onclick=refreshStatus;connect();
</script></body></html>'''

@dataclass
class PreparedInjectedSimulation:
    simulation_id: str
    config: dict[str, Any]
    events: list[CanonicalEvent]
    records: list[dict[str, Any]]
    ground_truth_by_window: dict[int, dict[str, Any]]
    dataset_stats: dict[str, Any]
    artifact_dir: Path
    max_windows: int
    estimated_windows: int


class InMemoryEventAdapter:
    """Small adapter shim accepted by the unchanged production Pipeline.run()."""

    def __init__(self, events: Iterable[CanonicalEvent], stats: dict[str, Any] | None = None):
        self._events = list(events)
        self._stats = dict(stats or {})
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def iter_events(self):
        if not self._loaded:
            self.load()
        yield from self._events

    def stats(self) -> dict[str, Any]:
        return dict(self._stats)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_simulation_status(artifact_dir: Path, payload: dict[str, Any]) -> None:
    _atomic_json(artifact_dir / "simulation_status.json", payload)


def prepare_injected_simulation(
    config: dict[str, Any],
    *,
    project_root: str | Path,
    simulation_id: str,
    seed: int = 20261016,
    severity: str = "medium",
    preserve_volume: bool = False,
    max_events: int = 150_000,
    max_windows: int = 160,
    families: list[str] | None = None,
) -> PreparedInjectedSimulation:
    """Load a bounded real timeline, inject six families, and save label sidecars."""
    if severity not in {"low", "medium", "high"}:
        raise ValueError("severity must be low, medium, or high")
    if max_events < 10_000 or max_events > 250_000:
        raise ValueError("max_events must be in the range 10000..250000")
    if max_windows < 64 or max_windows > 672:
        raise ValueError("max_windows must be in the range 64..672")
    if not simulation_id or any(ch not in "0123456789abcdef-" for ch in simulation_id.lower()):
        raise ValueError("simulation_id is invalid")

    root = Path(project_root).resolve()
    cfg = deepcopy(config)
    ds = cfg.setdefault("dataset", {})
    adapter_name = str(ds.get("adapter", "higgs")).lower()
    # The injection simulation is deliberately bounded and uses chronological
    # sampling; ordinary dashboard replay and its source config remain unchanged.
    if adapter_name != "higgs":
        raise ValueError("Injected timeline simulation currently requires the local Higgs Twitter interaction adapter")
    ds["mode"] = "sample"
    sample = ds.setdefault("sample", {})
    sample["max_events"] = int(max_events)
    sample.setdefault("strategy", "chronological_head")
    sample.setdefault("prefetch_multiplier", 20)
    sample["seed"] = int(seed)

    dataset_path = Path(str(ds.get("file_path", "data/raw/higgs-activity_time.txt")))
    if not dataset_path.is_absolute():
        dataset_path = (root / dataset_path).resolve()
    ds["file_path"] = str(dataset_path)
    adapter = get_adapter(adapter_name, ds)
    adapter.load()
    events = list(adapter.iter_events())
    stats = adapter.stats()
    if len(events) < 10_000:
        raise ValueError(f"Only {len(events)} events loaded; increase available dataset/sample size")

    stream_cfg = cfg.get("stream", {}) or {}
    estimated = estimate_window_count(events, stream_cfg, max_windows)
    if estimated < 64:
        raise ValueError(
            f"Only {estimated} replay windows are available; at least 64 are required "
            "for warm-up plus six separated anomaly families. Increase --max-events."
        )

    selected_families = set(families or [family for family, _ in SIMULATION_FAMILIES])
    unknown = selected_families - {family for family, _ in SIMULATION_FAMILIES}
    if unknown:
        raise ValueError(f"Unsupported simulation families: {sorted(unknown)}")
    chosen = [(family, mode) for family, mode in SIMULATION_FAMILIES if family in selected_families]
    if len(chosen) < 1:
        raise ValueError("At least one anomaly family must be selected")

    warmup = int((cfg.get("anomaly", {}) or {}).get("min_history_windows", 22))
    max_span = 8 if severity == "high" else 7 if severity == "medium" else 4
    low = max(warmup + 2, 24)
    high = estimated - max_span - 2
    if high <= low or high - low < (len(chosen) - 1) * (max_span + 2):
        # A minimal fallback allows lower family counts, but never permits overlap
        # or places injections inside the warm-up embargo.
        min_required = low + (len(chosen) - 1) * (max_span + 2) + max_span + 2
        if estimated < min_required:
            raise ValueError(
                f"Need at least {min_required} windows for {len(chosen)} families at severity {severity}; "
                f"only {estimated} are available. Increase --max-events or choose lower severity."
            )
    # Use a deterministic spread, with no overlap and a full feature-history buffer.
    min_gap = max_span + 2
    latest = estimated - max_span - 2
    targets = []
    cursor = low
    for index in range(len(chosen)):
        remaining = len(chosen) - index - 1
        latest_here = latest - remaining * min_gap
        if index == len(chosen) - 1:
            target = latest_here
        else:
            target = int(round(low + index * (latest - low) / max(1, len(chosen) - 1)))
            target = min(target, latest_here)
        if targets:
            target = max(target, targets[-1] + min_gap)
        if target > latest_here:
            target = latest_here
        targets.append(target)
    if len(set(targets)) != len(targets):
        raise ValueError("Could not place unique non-overlapping injection windows")

    specs = []
    for idx, ((family, mode), target) in enumerate(zip(chosen, targets)):
        params = get_severity_params(family, severity)
        duration = int(params.get("duration_windows", 1))
        specs.append(InjectionSpec(
            anomaly_type=family,
            target_window=int(target),
            severity=severity,
            duration_windows=duration,
            persist_windows=int(params.get("persist_windows", 0)),
            n_nodes=int(params.get("n_nodes", 0)),
            mode=mode,
            preserve_volume=bool(preserve_volume),
            seed=int(seed + idx * 1009),
        ))

    warmup_windows = int((cfg.get("anomaly", {}) or {}).get("min_history_windows", 22))
    injector = RealisticTemporalInjector(
        window_minutes=int(stream_cfg.get("window_minutes", 15)),
        warmup_windows=warmup_windows,
        seed=int(seed),
        volume_preservation_tolerance=0.05,
    )
    injected_events, records = injector.inject(events, specs)
    if len(records) != len(specs):
        raise RuntimeError(f"Expected {len(specs)} injections but injector created {len(records)}")
    record_dicts = [injector.record_to_dict(record) for record in records]

    labels: dict[int, dict[str, Any]] = {
        wid: {"window_id": wid, "positive": 0, "anomaly_types": [], "injection_ids": []}
        for wid in range(estimated)
    }
    for rec in record_dicts:
        start = int(rec["start_window"])
        end = int(rec["end_window"])
        if start < 0 or end >= estimated:
            raise RuntimeError(f"Injection {rec['injection_id']} escaped replay range")
        for wid in range(start, end + 1):
            labels[wid]["positive"] = 1
            labels[wid]["anomaly_types"].append(rec["anomaly_type"])
            labels[wid]["injection_ids"].append(rec["injection_id"])

    artifact_dir = (root / "research_runs" / "injected_timeline" / simulation_id).resolve()
    artifact_dir.relative_to((root / "research_runs" / "injected_timeline").resolve())
    artifact_dir.mkdir(parents=True, exist_ok=False)
    # Put the isolated database beside the artifacts. Never reuse or overwrite the
    # standard SNA database from settings.yaml.
    cfg.setdefault("storage", {})["path"] = str(artifact_dir / "simulation.sqlite")
    cfg.setdefault("dataset", {})["name"] = f"{ds.get('name', 'higgs')}_injected_simulation"
    cfg["simulation"] = {
        "enabled": True,
        "simulation_id": simulation_id,
        "kind": "historical_timeline_with_synthetic_anomaly_episodes",
        "seed": int(seed),
        "severity": severity,
        "preserve_volume_requested": bool(preserve_volume),
        "ground_truth_sidecar_only": True,
        "families": [family for family, _ in chosen],
        "source_dataset": str(ds.get("name", "higgs")),
        "source_event_count": len(events),
        "max_windows": int(max_windows),
    }

    config_export = deepcopy(cfg)
    config_export["storage"]["path"] = "simulation.sqlite"
    (artifact_dir / "simulation_config.yaml").write_text(yaml.safe_dump(config_export, sort_keys=False), encoding="utf-8")
    _atomic_json(artifact_dir / "injection_records.json", {
        "schema_version": 1,
        "injector_version": injector.injector_version,
        "simulation_id": simulation_id,
        "seed": int(seed),
        "records": record_dicts,
    })
    with (artifact_dir / "ground_truth_labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["window_id", "positive", "anomaly_types", "injection_ids"])
        writer.writeheader()
        for wid in sorted(labels):
            row = labels[wid]
            writer.writerow({
                "window_id": wid,
                "positive": row["positive"],
                "anomaly_types": ";".join(row["anomaly_types"]),
                "injection_ids": ";".join(row["injection_ids"]),
            })
    status = {
        "simulation_id": simulation_id,
        "status": "PREPARED",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact_dir": str(artifact_dir.relative_to(root)),
        "source_events": len(events),
        "injected_events": sum(int(r.get("n_events_injected", 0)) for r in record_dicts),
        "removed_baseline_events": sum(int(r.get("n_baseline_events_removed", 0)) for r in record_dicts),
        "estimated_windows": estimated,
        "families": [family for family, _ in chosen],
        "labels_are_detector_inputs": False,
    }
    write_simulation_status(artifact_dir, status)
    return PreparedInjectedSimulation(
        simulation_id=simulation_id,
        config=cfg,
        events=injected_events,
        records=record_dicts,
        ground_truth_by_window=labels,
        dataset_stats=stats,
        artifact_dir=artifact_dir,
        max_windows=min(int(max_windows), estimated),
        estimated_windows=estimated,
    )


def finalize_injected_simulation(
    prepared: PreparedInjectedSimulation | None,
    *,
    status: str,
    run_id: str | None,
    prediction_rows: list[dict[str, Any]],
    error: str | None = None,
) -> dict[str, Any] | None:
    if prepared is None:
        return None
    artifact_dir = prepared.artifact_dir
    row_fields = [
        "window_id", "timestamp", "event_count", "ground_truth_positive",
        "ground_truth_anomaly_types", "anomaly_score", "anomaly_flag",
        "detector_sources", "detector_votes", "risk_level", "risk_score",
        "decision_action", "mitigation_action", "mitigation_evaluated",
        "mitigation_accepted", "mitigation_result_accepted",
        "decision_action_non_no_action", "run_id",
    ]
    with (artifact_dir / "pipeline_window_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(prediction_rows)

    evaluable_rows = [r for r in prediction_rows if r.get("anomaly_flag") is not None]
    tp = sum(int(bool(r.get("ground_truth_positive"))) == 1 and bool(r.get("anomaly_flag")) for r in evaluable_rows)
    fp = sum(not bool(r.get("ground_truth_positive")) and bool(r.get("anomaly_flag")) for r in evaluable_rows)
    tn = sum(not bool(r.get("ground_truth_positive")) and not bool(r.get("anomaly_flag")) for r in evaluable_rows)
    fn = sum(bool(r.get("ground_truth_positive")) and not bool(r.get("anomaly_flag")) for r in evaluable_rows)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and (precision + recall) else 0.0 if precision is not None and recall is not None else None
    false_positive_rate = fp / (fp + tn) if (fp + tn) else None
    counts = {
        "windows_processed": len(prediction_rows),
        "windows_with_detector_ready": len(evaluable_rows),
        "ground_truth_positive_windows_processed": sum(int(r.get("ground_truth_positive", 0) or 0) for r in prediction_rows),
        "detector_flagged_windows": sum(bool(r.get("anomaly_flag")) for r in evaluable_rows),
        "mitigation_proposed_windows": sum(
            bool(r.get("decision_action_non_no_action", str(r.get("decision_action", "NO_ACTION")) != "NO_ACTION"))
            for r in prediction_rows
        ),
        # This mirrors app/pipeline.py's n_accepted counter, which increments
        # when MitigationResult.accepted is true, whether or not the report's
        # stricter counterfactual-verified condition is met.
        "pipeline_mitigation_accepted_windows": sum(bool(r.get("mitigation_result_accepted")) for r in prediction_rows),
        "mitigation_evaluated_windows": sum(bool(r.get("mitigation_evaluated")) for r in prediction_rows),
        # Strict measure: accepted=True AND cf_evaluated=True AND not NO_ACTION.
        "mitigation_accepted_windows": sum(bool(r.get("mitigation_accepted")) for r in prediction_rows),
    }
    synthetic_metrics = {
        "evaluation_source": "synthetic_injection_sidecar_joined_after_pipeline_inference",
        "n_evaluable_windows": len(evaluable_rows),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "false_positive_rate": false_positive_rate,
        "note": "Descriptive synthetic-benchmark metrics only; not independently labelled real-world scientific evidence.",
    }
    summary = {
        "schema_version": 1,
        "simulation_id": prepared.simulation_id,
        "status": status,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset_stats": prepared.dataset_stats,
        "injection_count": len(prepared.records),
        "injection_records": prepared.records,
        "requested_windows": prepared.max_windows,
        "available_windows": prepared.estimated_windows,
        "source_events": prepared.dataset_stats.get("total", len(prepared.events)),
        "injected_events": sum(int(r.get("n_events_injected", 0)) for r in prepared.records),
        "removed_baseline_events": sum(int(r.get("n_baseline_events_removed", 0)) for r in prepared.records),
        "metrics_are_descriptive_only": True,
        "research_readiness": "synthetic_demo_not_scientific_validation",
        "ground_truth_used_for_detector_input": False,
        "counts": counts,
        "synthetic_detection_metrics": synthetic_metrics,
        "error": error,
        "artifacts": [
            "simulation_config.yaml", "injection_records.json", "ground_truth_labels.csv",
            "pipeline_window_results.csv", "simulation.sqlite", "summary.json", "report.md",
        ],
    }
    _atomic_json(artifact_dir / "summary.json", summary)
    write_simulation_status(artifact_dir, {
        "simulation_id": prepared.simulation_id,
        "status": status,
        "run_id": run_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "artifact_dir": str(artifact_dir),
        "counts": counts,
        "error": error,
    })
    report = [
        "# Injected Timeline Simulation Report", "",
        f"- Simulation ID: `{prepared.simulation_id}`",
        f"- Pipeline status: `{status}`",
        f"- Pipeline run ID: `{run_id or 'not created'}`",
        f"- Windows processed: {counts['windows_processed']}",
        f"- Synthetic anomaly families: {', '.join(summary['injection_records'][i]['anomaly_type'] for i in range(len(summary['injection_records'])))}",
        "- Ground-truth labels are saved separately and were not passed to detector/risk/agent/mitigation components.",
        "- Mitigation outcomes are simulations evaluated on the current graph state; no real social-media actions were executed.",
        "- This is a synthetic integration demonstration, not scientific validation or a production alert-quality claim.",
        "", "## Synthetic-label detection metrics", "",
        f"- Evaluated windows (warm-up/unready detector windows excluded): {synthetic_metrics['n_evaluable_windows']}",
        f"- TP={tp}; FP={fp}; TN={tn}; FN={fn}",
        f"- Precision={precision}; Recall={recall}; F1={f1}; FPR={false_positive_rate}",
        "- Labels are synthetic injection annotations joined after inference; interpret only as a controlled simulation result.",
        "", "## Descriptive window counts", "",
        f"- Ground-truth positive windows processed: {counts['ground_truth_positive_windows_processed']}",
        f"- Detector-flagged windows: {counts['detector_flagged_windows']}",
        f"- Decision windows proposing a non-NO_ACTION action: {counts['mitigation_proposed_windows']}",
        f"- Pipeline raw `MitigationResult.accepted` windows: {counts['pipeline_mitigation_accepted_windows']}",
        f"- Windows where a counterfactual was evaluated: {counts['mitigation_evaluated_windows']}",
        f"- Counterfactual-verified accepted interventions: {counts['mitigation_accepted_windows']}",
        "- Accounting note: the production Pipeline log/run counter uses `MitigationResult.accepted`; this report's verified-intervention count additionally requires counterfactual evaluation and a non-NO_ACTION action. These counts are intentionally distinct.",
    ]
    if error:
        report.extend(["", "## Error", "", error])
    (artifact_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def prediction_row(result: Any, ground_truth: dict[str, Any], run_id: str | None) -> dict[str, Any]:
    def to_dict(value):
        try:
            return value.to_dict()
        except Exception:
            return {}
    event = to_dict(result.anomaly_event)
    risk = to_dict(result.risk)
    decision = to_dict(result.decision)
    mitigation = to_dict(result.mitigation)
    details = event.get("details", {}) or {}
    per_detector = details.get("per_detector", {}) or {}
    ready_votes = [
        value for value in per_detector.values()
        if isinstance(value, dict) and bool(value.get("ready"))
    ]
    # AnomalyEvent intentionally stores per-detector booleans in details; it
    # does not have an `is_anomaly` field. Warm-up windows with no ready
    # detector are marked None and excluded from synthetic metric denominators.
    anomaly_flag = any(bool(value.get("is_anomaly")) for value in ready_votes) if ready_votes else None
    detector_votes = ";".join(
        f"{name}:{'anomaly' if bool(value.get('is_anomaly')) else 'normal'}"
        for name, value in sorted(per_detector.items()) if isinstance(value, dict) and value.get("ready")
    )
    end_time = getattr(result.anomaly_event, "end_time", None)
    cf_evaluated = bool(mitigation.get("cf_evaluated", mitigation.get("evaluated", False)))
    chosen_action = str(decision.get("action", mitigation.get("action", "NO_ACTION")) or "NO_ACTION")
    raw_accepted = mitigation.get("accepted") is True
    # A NO_ACTION/fallback result is not a successfully accepted intervention;
    # require an evaluated counterfactual for accepted mitigation counts.
    mitigation_accepted = bool(cf_evaluated and raw_accepted and chosen_action != "NO_ACTION")
    return {
        "window_id": int(result.window_id),
        "timestamp": end_time.isoformat() if hasattr(end_time, "isoformat") else end_time,
        "event_count": int(getattr(result.snapshot, "event_count", 0) or 0),
        "ground_truth_positive": int(ground_truth.get("positive", 0)),
        "ground_truth_anomaly_types": ";".join(ground_truth.get("anomaly_types", [])),
        "anomaly_score": event.get("score", event.get("anomaly_score")),
        "anomaly_flag": anomaly_flag,
        "detector_sources": ";".join(str(x) for x in event.get("sources", []) or []),
        "detector_votes": detector_votes,
        "risk_level": risk.get("risk_level", event.get("risk")),
        "risk_score": risk.get("risk_score", risk.get("score")),
        "decision_action": chosen_action,
        "decision_action_non_no_action": chosen_action != "NO_ACTION",
        "mitigation_action": mitigation.get("action"),
        "mitigation_evaluated": cf_evaluated,
        "mitigation_result_accepted": raw_accepted,
        "mitigation_accepted": mitigation_accepted,
        "run_id": run_id,
    }

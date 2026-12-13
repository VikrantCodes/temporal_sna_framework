"""Research-job REST API and lightweight status page."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.research.job_manager import JobConflict, JobNotFound, JobValidationError, ResearchJobManager


class ResearchJobRequest(BaseModel):
    config: str = "app/config/research.yaml"
    overlays: list[str] = Field(default_factory=list)
    benchmark: Literal["auto", "on", "off"] = "auto"
    max_windows: int | None = Field(default=None, ge=1, le=1_000_000)
    seeds: list[int] | None = None
    agentic: Literal["auto", "on", "off"] = "auto"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


RESEARCH_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Temporal SNA — Research Jobs</title>
<style>
:root{color-scheme:dark;--bg:#0b0f16;--card:#151d2c;--line:#293449;--text:#e8edf7;--muted:#a6b0c3;--accent:#7d9cff;--danger:#ff7c89}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px}h1{margin:0 0 8px}p,.muted{color:var(--muted)}a{color:var(--accent)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:16px 0}
label{display:block;color:var(--muted);margin:12px 0 5px}input,select{width:100%;padding:9px;border:1px solid var(--line);border-radius:7px;background:#0d1421;color:var(--text)}button{padding:9px 12px;margin:10px 6px 0 0;border:1px solid var(--line);border-radius:7px;background:#24324b;color:var(--text);cursor:pointer}button:disabled{opacity:.45;cursor:default}.danger{color:var(--danger)}pre{white-space:pre-wrap;word-break:break-word;background:#070b12;border-radius:8px;padding:12px;max-height:360px;overflow:auto}.job{padding:12px;border:1px solid var(--line);border-radius:8px;margin:10px 0}.row{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}.status{font-weight:700;letter-spacing:.04em}.small{font-size:12px;color:var(--muted)}
</style></head><body><main>
<div class="row"><div><h1>Research Jobs</h1><p>Asynchronous wrapper around the existing <code>research.py</code> CLI. Baseline replay remains separate.</p></div><a href="/">← Dashboard selector</a></div>
<section class="card"><h2>Launch a research job</h2><p class="muted">Jobs are isolated, persisted, and limited to one active worker. A research run may be CPU/GPU intensive.</p>
<form id="job-form"><div class="grid"><div><label for="config">Research config (project-relative YAML)</label><input id="config" value="app/config/research.yaml" required></div><div><label for="overlay">Optional overlay (project-relative YAML)</label><input id="overlay" placeholder="e.g. research_remaining.yaml"></div>
<div><label for="benchmark">Benchmark mode</label><select id="benchmark"><option>auto</option><option>on</option><option>off</option></select></div><div><label for="agentic">Agentic mode</label><select id="agentic"><option>auto</option><option>off</option><option>on</option></select></div>
<div><label for="windows">Maximum windows (blank = config default)</label><input id="windows" type="number" min="1" max="1000000" placeholder="e.g. 20"></div><div><label for="seeds">Seeds (comma-separated, optional)</label><input id="seeds" placeholder="42,101,202"></div></div><button id="submit" type="submit">Start research job</button><span id="form-msg" class="muted" role="status"></span></form></section>
<div class="grid"><section class="card"><div class="row"><h2>Job history</h2><button id="refresh">Refresh</button></div><div id="jobs" aria-live="polite">Loading…</div></section>
<section class="card"><h2>Selected job</h2><div id="details" class="muted">Select a job to view status and logs.</div><div class="row"><button id="cancel" disabled>Cancel job</button><button id="logs">Refresh logs</button><button id="report">Load report</button></div><h3>Worker log tail</h3><pre id="log">No job selected.</pre><h3>Report</h3><pre id="report-content">No report loaded.</pre></section></div>
</main><script>
const $=id=>document.getElementById(id);let selected=null;let refreshTimer=null;
async function api(url,opts={}){const r=await fetch(url,{headers:{'Content-Type':'application/json'},...opts});const t=await r.text();let data;try{data=JSON.parse(t)}catch{data={detail:t}}if(!r.ok)throw new Error(data.detail||`HTTP ${r.status}`);return data}
function escapeHtml(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function refreshJobs(){try{const jobs=await api('/api/research/jobs');$('jobs').innerHTML=jobs.length?jobs.map(j=>`<div class="job"><div class="row"><span class="status">${escapeHtml(j.status)}</span><button data-select="${escapeHtml(j.job_id)}">Inspect</button></div><div><code>${escapeHtml(j.job_id)}</code></div><div class="small">Created ${escapeHtml(j.created_at)}${j.error?`<div class="danger">${escapeHtml(j.error)}</div>`:''}</div></div>`).join(''):'<p class="muted">No research jobs have been submitted.</p>';document.querySelectorAll('[data-select]').forEach(b=>b.addEventListener('click',()=>selectJob(b.dataset.select)));}catch(e){$('jobs').textContent=`Could not load jobs: ${e.message}`}}
async function selectJob(id){selected=id;await refreshSelected()}
async function refreshSelected(){if(!selected)return;try{const j=await api(`/api/research/jobs/${encodeURIComponent(selected)}`);$('details').innerHTML=`<p><b>${escapeHtml(j.status)}</b> · <code>${escapeHtml(j.job_id)}</code></p><p>Created: ${escapeHtml(j.created_at)}<br>Started: ${escapeHtml(j.started_at||'—')}<br>Finished: ${escapeHtml(j.finished_at||'—')}<br>Exit code: ${escapeHtml(j.exit_code??'—')}<br>Artifacts: <code>${escapeHtml(j.output_dir)}</code></p>${j.error?`<p class="danger">${escapeHtml(j.error)}</p>`:''}<p class="small">Config: ${escapeHtml(j.spec.config)} · Benchmark: ${escapeHtml(j.spec.benchmark)} · Agentic: ${escapeHtml(j.spec.agentic)}</p>`;$('cancel').disabled=!['QUEUED','RUNNING','CANCELLING'].includes(j.status);await loadLogs();}catch(e){$('details').textContent=`Error: ${e.message}`}}
async function loadLogs(){if(!selected)return;try{const d=await api(`/api/research/jobs/${encodeURIComponent(selected)}/logs`);$('log').textContent=(d.truncated?'[earlier log content omitted]\n':'')+d.log;}catch(e){$('log').textContent=e.message}}
async function loadReport(){if(!selected)return;try{const d=await api(`/api/research/jobs/${encodeURIComponent(selected)}/report`);$('report-content').textContent=d.markdown_report?`${d.markdown_report.path}\n\n${d.markdown_report.content}`:d.json_report?JSON.stringify(d.json_report.content,null,2):'No report artifact found yet.';}catch(e){$('report-content').textContent=e.message}}
$('job-form').addEventListener('submit',async e=>{e.preventDefault();$('submit').disabled=true;$('form-msg').textContent='Submitting…';try{const overlay=$('overlay').value.trim();const windows=$('windows').value.trim();const seedText=$('seeds').value.trim();const body={config:$('config').value.trim(),overlays:overlay?[overlay]:[],benchmark:$('benchmark').value,agentic:$('agentic').value,max_windows:windows?Number(windows):null,seeds:seedText?seedText.split(',').map(s=>Number(s.trim())):null};const j=await api('/api/research/jobs',{method:'POST',body:JSON.stringify(body)});selected=j.job_id;$('form-msg').textContent=`Created ${j.job_id}`;await refreshJobs();await refreshSelected();}catch(e){$('form-msg').textContent=e.message;}finally{$('submit').disabled=false;}});
$('refresh').addEventListener('click',refreshJobs);$('logs').addEventListener('click',loadLogs);$('report').addEventListener('click',loadReport);$('cancel').addEventListener('click',async()=>{if(!selected)return;try{await api(`/api/research/jobs/${encodeURIComponent(selected)}/cancel`,{method:'POST',body:'{}'});await refreshSelected();await refreshJobs();}catch(e){$('details').textContent=e.message}});
refreshJobs();refreshTimer=setInterval(async()=>{await refreshJobs();await refreshSelected()},2500);
</script></body></html>'''


def create_research_router(manager: ResearchJobManager) -> APIRouter:
    router = APIRouter()

    def translate_job_error(exc: Exception) -> HTTPException:
        if isinstance(exc, JobNotFound):
            return HTTPException(status_code=404, detail=str(exc))
        if isinstance(exc, JobConflict):
            return HTTPException(status_code=409, detail=str(exc))
        if isinstance(exc, JobValidationError):
            return HTTPException(status_code=422, detail=str(exc))
        return HTTPException(status_code=500, detail="Research job operation failed")

    @router.get("/research", response_class=HTMLResponse, include_in_schema=False)
    async def research_page():
        return HTMLResponse(RESEARCH_HTML)

    @router.post("/api/research/jobs", status_code=status.HTTP_202_ACCEPTED)
    async def submit_job(body: ResearchJobRequest):
        try:
            return await manager.submit(body.model_dump() if hasattr(body, "model_dump") else body.dict())
        except (JobNotFound, JobConflict, JobValidationError) as exc:
            raise translate_job_error(exc) from exc

    @router.get("/api/research/jobs")
    async def list_jobs(limit: int = Query(default=50, ge=1, le=100)):
        return await manager.list_jobs(limit)

    @router.get("/api/research/jobs/{job_id}")
    async def get_job(job_id: str):
        try:
            return await manager.get(job_id)
        except (JobNotFound, JobConflict, JobValidationError) as exc:
            raise translate_job_error(exc) from exc

    @router.get("/api/research/jobs/{job_id}/logs")
    async def get_logs(job_id: str, max_bytes: int = Query(default=65536, ge=1024, le=262144)):
        try:
            return await manager.logs(job_id, max_bytes=max_bytes)
        except (JobNotFound, JobConflict, JobValidationError) as exc:
            raise translate_job_error(exc) from exc

    @router.post("/api/research/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str):
        try:
            return await manager.cancel(job_id)
        except (JobNotFound, JobConflict, JobValidationError) as exc:
            raise translate_job_error(exc) from exc

    @router.get("/api/research/jobs/{job_id}/artifacts")
    async def get_artifacts(job_id: str):
        try:
            return await manager.artifacts(job_id)
        except (JobNotFound, JobConflict, JobValidationError) as exc:
            raise translate_job_error(exc) from exc

    @router.get("/api/research/jobs/{job_id}/report")
    async def get_report(job_id: str):
        try:
            return await manager.report(job_id)
        except (JobNotFound, JobConflict, JobValidationError) as exc:
            raise translate_job_error(exc) from exc

    return router

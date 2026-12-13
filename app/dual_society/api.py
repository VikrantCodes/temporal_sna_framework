from __future__ import annotations
import json, os, re
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

RUNS_ROOT = Path(os.getenv("DUAL_SOCIETY_RUNS_DIR", "research_runs/comparative_social_observatory"))
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")

def _root() -> Path:
    return Path(os.getenv("DUAL_SOCIETY_RUNS_DIR",str(RUNS_ROOT))).expanduser().resolve()

def _run_dir(run_id: str) -> Path:
    if not ID_RE.fullmatch(run_id): raise HTTPException(400,"invalid run id")
    root=_root()
    direct=(root/run_id).resolve()
    if direct.is_dir() and (direct/"run_summary.json").is_file() and root in direct.parents:
        return direct
    # Paired conditioning-comparison runs are nested under condition_arms/{mode}/{run_id}.
    matches=[]
    if root.exists():
        for report in root.rglob("run_summary.json"):
            candidate=report.parent.resolve()
            if candidate.name==run_id and root in candidate.parents:
                matches.append(candidate)
    if len(matches)==1: return matches[0]
    if len(matches)>1: raise HTTPException(409,"run id is ambiguous beneath configured runs root")
    raise HTTPException(404,"run not found")

def _latest_dir() -> Path | None:
    root=_root(); ptr=root/"latest.json"
    if ptr.exists():
        try:
            d=json.loads(ptr.read_text(encoding="utf-8")); p=Path(d.get("run_dir","")).resolve()
            if (p==root or root in p.parents) and (p/"run_summary.json").is_file(): return p
        except Exception: pass
    candidates=[report.parent for report in root.rglob("run_summary.json")] if root.exists() else []
    candidates=[p for p in candidates if root in p.resolve().parents]
    return max(candidates,key=lambda p:p.stat().st_mtime) if candidates else None

def mount_dual_society_routes(app):
    router=APIRouter()
    dashboard=Path(__file__).with_name("dashboard.html")
    @router.get("/dual-society",response_class=HTMLResponse,tags=["comparative-social-observatory"])
    async def dual_society_dashboard():
        if not dashboard.exists(): raise HTTPException(500,"dual-society dashboard asset missing")
        return HTMLResponse(dashboard.read_text(encoding="utf-8"))
    @router.get("/api/dual-society/latest",tags=["comparative-social-observatory"])
    async def latest_report():
        p=_latest_dir()
        if not p: raise HTTPException(404,"no comparative social observatory run yet")
        return json.loads((p/"run_summary.json").read_text(encoding="utf-8"))
    @router.get("/api/dual-society/runs",tags=["comparative-social-observatory"])
    async def list_runs():
        root=_root(); rows=[]
        if root.exists():
            reports=sorted(root.rglob("run_summary.json"),key=lambda f:f.stat().st_mtime,reverse=True)
            for f in reports:
                p=f.parent
                try:
                    d=json.loads(f.read_text(encoding="utf-8")); rows.append({"run_id":d.get("run_id",p.name),"status":d.get("status"),"created_at_utc":d.get("created_at_utc"),"run_dir":str(p.relative_to(root)),"counts":d.get("counts",{}),"conditioning_mode":(d.get("configuration") or {}).get("conditioning_mode")})
                except Exception: continue
        return {"runs":rows,"count":len(rows)}
    @router.get("/api/dual-society/condition-comparison/latest",tags=["comparative-social-observatory"])
    async def latest_condition_comparison():
        f=_root()/"condition_arm_comparison.json"
        if not f.is_file(): raise HTTPException(404,"no paired conditioning comparison exists; run with --conditioning-mode compare")
        return json.loads(f.read_text(encoding="utf-8"))
    @router.get("/api/dual-society/runs/{run_id}",tags=["comparative-social-observatory"])
    async def run_report(run_id: str):
        p=_run_dir(run_id); f=p/"run_summary.json"
        if not f.exists(): raise HTTPException(404,"run report not found")
        return json.loads(f.read_text(encoding="utf-8"))
    @router.get("/api/dual-society/runs/{run_id}/timeline",tags=["comparative-social-observatory"])
    async def run_timeline(run_id: str):
        p=_run_dir(run_id); f=p/"timeline.json"
        if not f.exists(): raise HTTPException(404,"timeline not found")
        return json.loads(f.read_text(encoding="utf-8"))
    @router.get("/api/dual-society/runs/{run_id}/divergence",tags=["comparative-social-observatory"])
    async def run_divergence(run_id: str):
        p=_run_dir(run_id); f=p/"divergence_events.csv"
        if not f.exists(): raise HTTPException(404,"divergence artifacts not found")
        import csv
        with f.open(encoding="utf-8",newline="") as handle: return {"events":list(csv.DictReader(handle))}
    app.include_router(router)
    # Add a selector link without changing the existing HTML file or replay API.
    try:
        from app.api import server as server_module
        text=server_module.SELECTOR_HTML
        marker="<footer>Temporal SNA Framework</footer>"
        link='<div style="margin-top:16px"><a class="card" href="/dual-society"><h2>Comparative Social Observatory</h2><span>Paired historical-human and simulated-AI social networks, divergence and counterfactual audits.</span></a></div>'
        if marker in text and "Comparative Social Observatory" not in text:
            server_module.SELECTOR_HTML=text.replace(marker,link+marker)
    except Exception:
        # Router functionality remains available at /dual-society even if the selector page differs locally.
        pass

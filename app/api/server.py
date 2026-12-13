"""
FastAPI + WebSocket Server
==========================
- Serves three views: / (selector), /dashboard (technical), /monitor (monitoring)
- All views share /ws and /api/replay/*.
- No analytical change; routing addition only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time as _time
from pathlib import Path
from typing import Optional, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from app.pipeline import Pipeline
from app.storage import Database, RepositoryBundle
from app.research.job_manager import ResearchJobManager
from app.api.research_routes import create_research_router
from app.research.injected_timeline_simulation import (
    INJECTED_SIMULATION_HTML,
    InjectedSimulationStartRequest,
    InMemoryEventAdapter,
    finalize_injected_simulation,
    prepare_injected_simulation,
    prediction_row,
    write_simulation_status,
    SIMULATION_FAMILIES,
)
import uuid

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Selector page (inline; no extra file required)
# ---------------------------------------------------------------------------
SELECTOR_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Temporal SNA — Select Dashboard</title>
<style>
  :root {
    --bg: #0b0f16; --card: #182030; --line: #232c40;
    --text: #e7ecf5; --muted: #8a94a8; --accent: #6d8cff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; background: var(--bg); color: var(--text);
         font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         display: flex; align-items: center; justify-content: center; }
  .wrap { text-align: center; max-width: 640px; padding: 40px; }
  h1 { margin: 0 0 8px; font-size: 26px; letter-spacing: 0.02em; }
  p { color: var(--muted); margin: 0 0 32px; font-size: 14px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  a.card { display: block; padding: 28px 20px; background: var(--card);
           border: 1px solid var(--line); border-radius: 14px;
           color: var(--text); text-decoration: none; transition: 0.15s ease; }
  a.card:hover { border-color: var(--accent); transform: translateY(-2px); }
  a.card h2 { margin: 0 0 8px; font-size: 16px; }
  a.card span { color: var(--muted); font-size: 12px; line-height: 1.5; }
  footer { margin-top: 40px; color: var(--muted); font-size: 11px; }
</style>
</head>
<body>
  <div class="wrap">
    <h1>Temporal SNA</h1>
    <p>Choose dashboard</p>
    <div class="grid">
      <a class="card" href="/dashboard">
        <h2>Technical Dashboard</h2>
        <span>Full analytical view: SNA metrics, detector scores, mitigation internals.</span>
      </a>
      <a class="card" href="/monitor">
        <h2>Monitoring Dashboard</h2>
        <span>Operator view: system status, risk, alerts, human-readable responses.</span>
      </a>
      <a class="card" href="/research">
        <h2>Research Jobs</h2>
        <span>Launch and monitor isolated research experiments, logs, artifacts and reports.</span>
      </a>
      <a class="card" href="/injected-simulation">
        <h2>Injected Timeline Simulation</h2>
        <span>Play a historical timeline with controlled synthetic anomalies through traditional detection and simulated mitigation.</span>
      </a>
    </div>
    <footer>Temporal SNA Framework</footer>
  </div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# WebSocket fan-out
# ---------------------------------------------------------------------------
class Broadcaster:
    def __init__(self):
        self._clients: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def register(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def unregister(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, payload: dict) -> None:
        if not self._clients:
            return
        msg = json.dumps(payload, default=str)
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._clients.discard(ws)


# ---------------------------------------------------------------------------
# Replay controller
# ---------------------------------------------------------------------------
class StartRequest(BaseModel):
    speed: Optional[float] = None


class SpeedRequest(BaseModel):
    speed: float


class ReplayState:
    SPEED_DELAYS = {0.5: 0.20, 1.0: 0.10, 2.0: 0.05, 5.0: 0.02, 10.0: 0.00}

    def __init__(self):
        self.state: str = "IDLE"
        self.run_id: Optional[str] = None
        self.task: Optional[asyncio.Task] = None
        self.speed: float = 1.0
        self.n_processed: int = 0
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._stop_flag = threading.Event()

    def delay(self) -> float:
        return self.SPEED_DELAYS.get(self.speed, 0.10)

    def reset_for_new_run(self) -> None:
        self.n_processed = 0
        self._stop_flag.clear()
        self._pause_event.set()

    def pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        self._pause_event.set()

    def should_stop(self) -> bool:
        return self._stop_flag.is_set()

    def wait_if_paused(self) -> None:
        while not self._pause_event.is_set():
            if self._stop_flag.is_set():
                return
            self._pause_event.wait(timeout=0.5)

    def request_stop(self) -> None:
        self._stop_flag.set()
        self._pause_event.set()


def _load_config(path: str = "app/config/settings.yaml") -> dict:
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)

def _extract_subgraph(graph, max_nodes: int = 200) -> dict | None:
    """
    Serialize a capped subgraph for visualization only.
    Reads the existing networkx graph; no scientific change.
    Caps by highest-degree nodes when the graph is larger than max_nodes.
    """
    if graph is None:
        return None
    try:
        total_nodes = int(graph.number_of_nodes())
        total_edges = int(graph.number_of_edges())
        if total_nodes == 0:
            return {
                "nodes": [], "edges": [],
                "total_nodes": 0, "total_edges": 0, "shown_nodes": 0,
            }

        degrees = dict(graph.degree())

        if total_nodes <= max_nodes:
            chosen = list(graph.nodes())
        else:
            chosen = [
                n for n, _ in sorted(
                    degrees.items(), key=lambda kv: -kv[1]
                )[:max_nodes]
            ]
        chosen_set = set(chosen)

        nodes_out = [
            {"id": str(n), "degree": int(degrees.get(n, 0))}
            for n in chosen
        ]
        edges_out = []
        for u, v, d in graph.edges(data=True):
            if u in chosen_set and v in chosen_set:
                edges_out.append({
                    "source": str(u),
                    "target": str(v),
                    "weight": float(d.get("weight", 1.0) or 1.0),
                })

        return {
            "nodes": nodes_out,
            "edges": edges_out,
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "shown_nodes": len(nodes_out),
        }
    except Exception:
        return None
    
# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def create_app(config_path: str = "app/config/settings.yaml") -> FastAPI:
    app = FastAPI(title="Temporal SNA Anomaly Framework")

    # BEGIN CSO-HAN API ADAPTER REGISTRATION v1.5.3
    from app.ingestion.cso_research_adapters import register_research_adapters
    register_research_adapters()
    # END CSO-HAN API ADAPTER REGISTRATION v1.5.3
    research_manager = ResearchJobManager(Path(__file__).resolve().parents[2])
    app.include_router(create_research_router(research_manager))
    app.state.research_job_manager = research_manager
    broadcaster = Broadcaster()
    replay = ReplayState()
    injected_simulation_registry: dict[str, dict] = {}

    dashboard_file = Path(__file__).parent / "dashboard.html"
    monitor_file = Path(__file__).parent / "monitor.html"

    # ---------------- HTML routes ----------------
    @app.get("/", response_class=HTMLResponse)
    async def root_selector():
        return HTMLResponse(SELECTOR_HTML)

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard_page():
        if dashboard_file.exists():
            return HTMLResponse(dashboard_file.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>dashboard.html missing</h1>", status_code=404)

    @app.get("/monitor", response_class=HTMLResponse)
    async def monitor_page():
        if monitor_file.exists():
            return HTMLResponse(monitor_file.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>monitor.html missing</h1>", status_code=404)

    @app.get("/api/health")
    async def health():
        return {"status": "ok"}

    @app.get("/api/config/thresholds")
    async def config_thresholds():
        cfg = _load_config(config_path)
        risk = cfg.get("risk", {}) or {}
        anomaly = cfg.get("anomaly", {}) or {}
        det = anomaly.get("detectors", {}) or {}
        mit = cfg.get("mitigation", {}) or {}
        return {
            "risk": {
                "thresholds": risk.get("thresholds", {}),
                "weights": risk.get("weights", {}),
                "persistence_window": risk.get("persistence_window"),
            },
            "anomaly": {
                "min_history_windows": anomaly.get("min_history_windows"),
                "zscore": {
                    "z_threshold": (det.get("zscore") or {}).get("z_threshold"),
                    "score_cap": (det.get("zscore") or {}).get("score_cap"),
                },
                "ewma": {
                    "alpha": (det.get("ewma") or {}).get("alpha"),
                    "beta": (det.get("ewma") or {}).get("beta"),
                    "cusum_h": (det.get("ewma") or {}).get("cusum_h"),
                    "score_cap": (det.get("ewma") or {}).get("score_cap"),
                },
                "fusion_weights": (anomaly.get("fusion") or {}).get("weights", {}),
            },
            "mitigation": {
                "lambda_cost": mit.get("lambda_cost"),
                "accept_threshold": mit.get("accept_threshold"),
            },
        }

    # ---------------- read-only REST ----------------
    def _repos() -> RepositoryBundle:
        cfg = _load_config(config_path)
        db_path = cfg.get("storage", {}).get(
            "path", "data/db/sna_framework.db"
        )
        return RepositoryBundle(Database(db_path))

    @app.get("/api/runs")
    async def runs():
        return JSONResponse(_repos().runs.list_recent(20))

    def _json_or_default(value, default):
        if value in (None, ""):
            return default
        try:
            return json.loads(value)
        except Exception:
            return default

    def _historical_window_payloads(run_id: str, limit: int = 500) -> tuple[dict | None, list[dict]]:
        """Build live-compatible window payloads from persisted DB rows.

        Historical graph/subgraph data are intentionally not synthesized because the
        database stores graph metrics, not the actual graph topology. Everything else
        needed by the dashboards is reconstructed from the persisted records.
        """
        repos = _repos()
        run = repos.runs.get(run_id)
        if not run:
            return None, []

        try:
            cfg = _json_or_default(run.get("config_json"), {})
            limit = max(1, min(int(limit), 2000))
        except Exception:
            cfg = {}
            limit = 500

        db = repos.db
        # Take the latest N persisted windows, then restore chronological order.
        wm_rows = db.query(
            "SELECT * FROM window_metrics WHERE run_id=? "
            "ORDER BY window_id DESC LIMIT ?",
            (run_id, limit),
        )
        wm_rows = list(reversed(wm_rows))

        def rows_by_window(table: str, order_column: str = "id") -> dict[int, dict]:
            rows = db.query(
                f"SELECT * FROM {table} WHERE run_id=? ORDER BY window_id ASC, {order_column} ASC",
                (run_id,),
            )
            out: dict[int, dict] = {}
            for row in rows:
                out[int(row["window_id"])] = row
            return out

        anomalies = rows_by_window("anomaly_events")
        risks = rows_by_window("risk_assessments")
        actions = rows_by_window("action_decisions")
        mitigations = rows_by_window("mitigation_results")

        payloads: list[dict] = []
        for wm in wm_rows:
            wid = int(wm["window_id"])
            ae_row = anomalies.get(wid) or {}
            rk_row = risks.get(wid) or {}
            ad_row = actions.get(wid) or {}
            mt_row = mitigations.get(wid) or {}

            ae_details = _json_or_default(ae_row.get("details_json"), {})
            ae = {
                "anomaly_id": ae_row.get("anomaly_id"),
                "window_id": wid,
                "start_time": wm.get("start_time"),
                "end_time": wm.get("end_time"),
                "sources": _json_or_default(ae_row.get("sources_json"), []),
                "score": ae_row.get("score") or 0.0,
                "level": ae_row.get("level") or "network",
                "risk": ae_row.get("risk") or (rk_row.get("risk_level") or "low"),
                "top_features": _json_or_default(ae_row.get("top_features_json"), []),
                "affected_nodes": ae_details.get("affected_nodes", []),
                "affected_communities": ae_details.get("affected_communities", []),
                "details": ae_details,
            }

            rk = {
                "window_id": wid,
                "anomaly_id": rk_row.get("anomaly_id") or ae_row.get("anomaly_id"),
                "start_time": wm.get("start_time"),
                "end_time": wm.get("end_time"),
                "anomaly_score": rk_row.get("risk_score") if rk_row else ae_row.get("score"),
                "risk_score": rk_row.get("risk_score") or 0.0,
                "risk_level": rk_row.get("risk_level") or ae_row.get("risk") or "low",
                "persistence": rk_row.get("persistence") or 0,
                "n_sources": rk_row.get("n_sources") or len(ae.get("sources") or []),
                "factors": _json_or_default(rk_row.get("factors_json"), {}),
                "explanation": rk_row.get("explanation") or "",
            }

            decision = {
                "window_id": wid,
                "action": ad_row.get("action") or "NO_ACTION",
                "targets": _json_or_default(ad_row.get("targets_json"), []),
                "parameters": _json_or_default(ad_row.get("params_json"), {}),
                "reason": ad_row.get("reason") or "",
                "confidence": ad_row.get("confidence") or 0.0,
                "source": ad_row.get("source") or "historical_db",
            }

            reduction_ratio = mt_row.get("reduction_ratio")
            reduction_pct = None
            if reduction_ratio is not None:
                try:
                    reduction_pct = float(reduction_ratio) * 100.0
                except Exception:
                    reduction_pct = None

            mt = {
                "window_id": wid,
                "action": mt_row.get("action") or decision["action"] or "NO_ACTION",
                "accepted": bool(mt_row.get("accepted")) if mt_row else False,
                "baseline_score": mt_row.get("baseline_score"),
                "counterfactual_score": mt_row.get("counterfactual_score"),
                "reduction": mt_row.get("reduction"),
                "reduction_ratio": reduction_ratio,
                "reduction_pct": reduction_pct,
                "intervention_cost": mt_row.get("intervention_cost") or 0.0,
                "mitigation_score": mt_row.get("mitigation_score"),
                "modifications": _json_or_default(mt_row.get("modifications_json"), {}),
                "tried_actions": _json_or_default(mt_row.get("tried_actions_json"), []),
                "source": mt_row.get("source") or "historical_db",
                "reason": mt_row.get("reason") or "",
                "cf_evaluated": mt_row.get("counterfactual_score") is not None,
            }

            sna = {
                "window_id": wid,
                "mode": "historical",
                "start_time": wm.get("start_time"),
                "end_time": wm.get("end_time"),
                "num_nodes": wm.get("num_nodes") or 0,
                "num_edges": wm.get("num_edges") or 0,
                "network": {
                    "num_nodes": wm.get("num_nodes") or 0,
                    "num_edges": wm.get("num_edges") or 0,
                    "density": wm.get("density") or 0.0,
                    "avg_degree": wm.get("avg_degree") or 0.0,
                    "max_degree": wm.get("max_degree") or 0,
                    "num_components": wm.get("num_components") or 0,
                    "giant_component_ratio": wm.get("giant_component_ratio") or 0.0,
                    "avg_clustering": wm.get("avg_clustering") or 0.0,
                    "transitivity": wm.get("transitivity") or 0.0,
                    "avg_edge_weight": wm.get("avg_edge_weight") or 0.0,
                },
                "communities": {
                    "modularity": wm.get("modularity") or 0.0,
                    "num_communities": wm.get("num_communities") or 0,
                    "largest_community_size": wm.get("largest_community_size") or 0,
                    "community_size_entropy": wm.get("community_entropy") or 0.0,
                },
            }

            payloads.append({
                "type": "window_result",
                "run_id": run_id,
                "window_id": wid,
                "timestamp": wm.get("end_time"),
                "window_event_count": None,
                "processed_events": None,
                "sna": sna,
                "anomaly_event": ae,
                "risk": rk,
                "decision": decision,
                "mitigation": mt,
                "subgraph": None,
                "historical": True,
            })

        return run, payloads

    @app.get("/api/run/{run_id}")
    async def run_detail(run_id: str):
        repos = _repos()
        run = repos.runs.get(run_id)
        if not run:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return JSONResponse({
            "run": run,
            "windows": repos.windows.get_recent(run_id, 500),
            "anomalies": repos.anomalies.get_recent(run_id, 200),
            "mitigations": repos.mitigations.get_recent(run_id, 200),
        })

    @app.get("/api/run/{run_id}/timeline")
    async def run_timeline(run_id: str, limit: int = 500):
        run, payloads = _historical_window_payloads(run_id, limit)
        if not run:
            return JSONResponse({"error": "not_found"}, status_code=404)
        cfg = _json_or_default(run.get("config_json"), {})
        return JSONResponse({
            "run": run,
            "dataset": cfg.get("dataset", {}).get("name") or run.get("dataset"),
            "mode": cfg.get("dataset", {}).get("mode", "full"),
            "window_minutes": cfg.get("stream", {}).get("window_minutes"),
            "source": "historical_database",
            "graph_available": False,
            "windows": payloads,
        })

    # ---------------- WebSocket ----------------
    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await broadcaster.register(ws)
        try:
            await ws.send_text(json.dumps({
                "type": "replay_status",
                "state": replay.state,
                "run_id": replay.run_id,
                "speed": replay.speed,
                "processed_events": replay.n_processed,
            }, default=str))
        except Exception:
            pass
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await broadcaster.unregister(ws)

    async def _broadcast_status() -> None:
        await broadcaster.broadcast({
            "type": "replay_status",
            "state": replay.state,
            "run_id": replay.run_id,
            "speed": replay.speed,
            "processed_events": replay.n_processed,
        })

    # ---------------- pipeline runner ----------------
    async def run_pipeline(max_windows: Optional[int] = None, injected_simulation: dict | None = None) -> None:
        run_id: Optional[str] = None
        stage = "configuration_load"
        simulation_context = None
        simulation_rows: list[dict] = []
        simulation_finalized = False
        simulation_id = str((injected_simulation or {}).get("simulation_id", "")) or None
        try:
            cfg = _load_config(config_path)
            if injected_simulation is not None:
                stage = "injected_stream_preparation"
                if simulation_id and simulation_id in injected_simulation_registry:
                    injected_simulation_registry[simulation_id]["status"] = "PREPARING"
                simulation_context = await asyncio.to_thread(
                    prepare_injected_simulation,
                    cfg,
                    project_root=Path.cwd(),
                    simulation_id=str(simulation_id),
                    seed=int(injected_simulation.get("seed", 1701)),
                    severity=str(injected_simulation.get("severity", "medium")),
                    preserve_volume=bool(injected_simulation.get("preserve_volume", False)),
                    max_events=int(injected_simulation.get("max_events", 150000)),
                    max_windows=int(injected_simulation.get("max_windows", 160)),
                    families=injected_simulation.get("families"),
                )
                cfg = simulation_context.config
                max_windows = min(int(max_windows or simulation_context.max_windows), simulation_context.max_windows)
                if simulation_id and simulation_id in injected_simulation_registry:
                    injected_simulation_registry[simulation_id].update({
                        "status": "PREPARED",
                        "artifact_dir": str(simulation_context.artifact_dir),
                        "max_windows": simulation_context.max_windows,
                        "estimated_windows": simulation_context.estimated_windows,
                        "families": [r["anomaly_type"] for r in simulation_context.records],
                    })
            stage = "pipeline_construction"
            pipeline = Pipeline(cfg, persist=True)
            if simulation_context is not None:
                # Reuse the production Pipeline without modifying its frozen source.
                # Only the input adapter is replaced with the injected event stream.
                pipeline.adapter = InMemoryEventAdapter(simulation_context.events, simulation_context.dataset_stats)
            stage = "storage_initialization"
            run_id = pipeline.init_storage()
            replay.run_id = run_id
            if simulation_context is not None:
                sim_status = {
                    "simulation_id": simulation_context.simulation_id,
                    "status": "RUNNING",
                    "run_id": run_id,
                    "artifact_dir": str(simulation_context.artifact_dir),
                    "started_at": _time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "labels_are_detector_inputs": False,
                }
                write_simulation_status(simulation_context.artifact_dir, sim_status)
                if simulation_id and simulation_id in injected_simulation_registry:
                    injected_simulation_registry[simulation_id].update(sim_status)

            # A stop request can arrive while configuration/storage is initializing.
            # Do not clear its stop flag or unexpectedly start processing afterward.
            if replay.should_stop():
                replay.state = "STOPPED"
                await broadcaster.broadcast({
                    "type": "run_finished",
                    "run_id": run_id,
                    "state": replay.state,
                })
                await _broadcast_status()
                return

            dataset_cfg = cfg.get("dataset", {})
            mode = dataset_cfg.get("mode", "full")
            sample_events = None
            if mode == "sample":
                sample_events = (dataset_cfg.get("sample") or {}).get("max_events")

            replay.state = "RUNNING"
            await broadcaster.broadcast({
                "type": "run_started",
                "run_id": run_id,
                "dataset": dataset_cfg.get("name"),
                "mode": mode,
                "sample_events": sample_events,
                "window_minutes": cfg.get("stream", {}).get("window_minutes"),
                **({"simulation_id": simulation_context.simulation_id,
                    "simulation_mode": "injected_timeline",
                    "injected_families": [r["anomaly_type"] for r in simulation_context.records],
                    "ground_truth_sidecar_only": True}
                   if simulation_context is not None else {}),
            })
            await _broadcast_status()

            loop = asyncio.get_running_loop()

            def _stream() -> None:
                for result in pipeline.run(max_windows=max_windows):
                    if replay.should_stop():
                        break
                    replay.wait_if_paused()
                    if replay.should_stop():
                        break

                    payload = result.to_dict()
                    if simulation_context is not None:
                        truth = simulation_context.ground_truth_by_window.get(
                            int(result.window_id),
                            {"positive": 0, "anomaly_types": [], "injection_ids": []},
                        )
                        # Evaluation truth is attached only after pipeline inference.
                        # It is not passed into detector, risk, agent or mitigation inputs.
                        payload["injected_simulation"] = {
                            "simulation_id": simulation_context.simulation_id,
                            "ground_truth_positive": int(truth.get("positive", 0)),
                            "anomaly_types": list(truth.get("anomaly_types", [])),
                            "injection_ids": list(truth.get("injection_ids", [])),
                            "ground_truth_sidecar_only": True,
                        }
                        simulation_rows.append(prediction_row(result, truth, run_id))
                    try:
                        payload["timestamp"] = result.anomaly_event.end_time.isoformat()
                    except Exception:
                        payload["timestamp"] = None
                    try:
                        win_count = int(result.snapshot.event_count or 0)
                    except Exception:
                        win_count = 0
                    payload["window_event_count"] = win_count
                    replay.n_processed += win_count
                    payload["processed_events"] = replay.n_processed

                    payload["subgraph"] = _extract_subgraph(
                        getattr(result.snapshot, "graph", None), max_nodes=200
                    )

                    asyncio.run_coroutine_threadsafe(
                        broadcaster.broadcast(payload), loop
                    )
                    _time.sleep(replay.delay())

            stage = "pipeline_execution"
            await loop.run_in_executor(None, _stream)
            replay.state = "STOPPED" if replay.should_stop() else "FINISHED"
            await broadcaster.broadcast({
                "type": "run_finished",
                "run_id": run_id,
                "state": replay.state,
            })
            await _broadcast_status()
            if simulation_context is not None:
                final_status = "COMPLETED" if replay.state == "FINISHED" else "STOPPED"
                simulation_summary = finalize_injected_simulation(
                    simulation_context, status=final_status, run_id=run_id,
                    prediction_rows=simulation_rows,
                )
                simulation_finalized = True
                if simulation_id and simulation_id in injected_simulation_registry:
                    injected_simulation_registry[simulation_id].update({
                        "status": final_status, "run_id": run_id,
                        "summary": simulation_summary,
                        "artifact_dir": str(simulation_context.artifact_dir),
                        "counts": (simulation_summary or {}).get("counts", {}),
                    })
                await broadcaster.broadcast({
                    "type": "injected_simulation_complete",
                    "simulation_id": simulation_context.simulation_id,
                    "status": final_status,
                    "summary": simulation_summary,
                })
        except asyncio.CancelledError:
            replay.request_stop()
            replay.state = "STOPPED"
            raise
        except Exception as e:
            logger.exception("[API] Pipeline failed during %s: %s", stage, e)
            replay.state = "STOPPED"
            if run_id is None:
                replay.run_id = None
            if simulation_context is not None and not simulation_finalized:
                try:
                    simulation_summary = finalize_injected_simulation(
                        simulation_context, status="FAILED", run_id=run_id,
                        prediction_rows=simulation_rows, error=f"{type(e).__name__}: {e}",
                    )
                    simulation_finalized = True
                    if simulation_id and simulation_id in injected_simulation_registry:
                        injected_simulation_registry[simulation_id].update({
                            "status": "FAILED", "run_id": run_id,
                            "summary": simulation_summary,
                            "artifact_dir": str(simulation_context.artifact_dir),
                            "error": f"{type(e).__name__}: {e}",
                        })
                except Exception:
                    logger.exception("[API] Could not finalize injected simulation artifacts")
            elif simulation_id and simulation_id in injected_simulation_registry:
                injected_simulation_registry[simulation_id].update({
                    "status": "FAILED", "error": f"{type(e).__name__}: {e}"
                })
            try:
                await broadcaster.broadcast({
                    "type": "error",
                    "run_id": run_id,
                    "stage": stage,
                    "error_type": type(e).__name__,
                    "message": str(e),
                    "state": replay.state,
                })
                await _broadcast_status()
            except Exception:
                logger.exception("[API] Failed to publish pipeline failure status")
        finally:
            # Defend against any path that exits while still marked active.
            if replay.state in ("RUNNING", "PAUSED"):
                replay.request_stop()
                replay.state = "STOPPED"
                try:
                    await _broadcast_status()
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.debug("[API] Failed to publish final replay status", exc_info=True)
            if injected_simulation is not None and not simulation_finalized:
                # Every prepared simulation receives a terminal artifact summary,
                # including an early stop during initialization or task cancellation.
                # This avoids an apparently stopped job that has injection sidecars
                # but no final status/report.
                terminal_status = "STOPPED" if replay.state == "STOPPED" else "FAILED"
                entry = injected_simulation_registry.get(simulation_id or "", {})
                if simulation_context is not None:
                    try:
                        simulation_summary = finalize_injected_simulation(
                            simulation_context,
                            status=terminal_status,
                            run_id=run_id,
                            prediction_rows=simulation_rows,
                            error=(
                                entry.get("error")
                                or ("Simulation stopped before all configured windows were processed"
                                    if terminal_status == "STOPPED" else
                                    "Simulation exited before artifact finalization")
                            ),
                        )
                        simulation_finalized = True
                        if simulation_id and simulation_id in injected_simulation_registry:
                            injected_simulation_registry[simulation_id].update({
                                "status": terminal_status,
                                "run_id": run_id,
                                "summary": simulation_summary,
                                "artifact_dir": str(simulation_context.artifact_dir),
                                "error": simulation_summary.get("error"),
                            })
                    except Exception:
                        logger.exception("[API] Could not finalize injected simulation during shutdown")
                elif simulation_id and simulation_id in injected_simulation_registry:
                    if entry.get("status") in {"QUEUED", "PREPARING", "PREPARED", "RUNNING"}:
                        entry["status"] = terminal_status
                        entry.setdefault(
                            "error",
                            "Simulation ended before an event stream and artifact directory could be prepared",
                        )

    @app.get("/injected-simulation", response_class=HTMLResponse, include_in_schema=False)
    async def injected_simulation_page():
        return HTMLResponse(INJECTED_SIMULATION_HTML)

    @app.post("/api/simulation/injected/start", status_code=202)
    async def start_injected_simulation(body: InjectedSimulationStartRequest):
        if replay.state in ("RUNNING", "PAUSED"):
            raise HTTPException(409, f"Replay already {replay.state}; stop it before starting an injected simulation")
        if replay.task is not None and not replay.task.done():
            raise HTTPException(409, "Previous replay is still shutting down")
        supported = {family for family, _ in SIMULATION_FAMILIES}
        if body.families is not None:
            unknown = set(body.families) - supported
            if unknown:
                raise HTTPException(422, f"Unsupported anomaly families: {sorted(unknown)}")
            if not body.families:
                raise HTTPException(422, "At least one anomaly family must be selected")
        simulation_id = uuid.uuid4().hex
        injected_simulation_registry[simulation_id] = {
            "simulation_id": simulation_id,
            "status": "QUEUED",
            "created_at": _time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "max_events": body.max_events,
            "max_windows": body.max_windows,
            "seed": body.seed,
            "severity": body.severity,
            "preserve_volume": body.preserve_volume,
        }
        replay.reset_for_new_run()
        replay.run_id = None
        replay.state = "RUNNING"
        replay.task = asyncio.create_task(
            run_pipeline(
                max_windows=body.max_windows,
                injected_simulation={**body.model_dump(), "simulation_id": simulation_id},
            )
        )
        return {
            "ok": True,
            "state": "QUEUED",
            "simulation_id": simulation_id,
            "status_url": f"/api/simulation/injected/{simulation_id}",
            "page_url": "/injected-simulation",
            "note": "Ground-truth annotations are held aside from the detector inputs.",
        }

    @app.get("/api/simulation/injected/{simulation_id}")
    async def injected_simulation_status(simulation_id: str):
        if len(simulation_id) != 32 or any(ch not in "0123456789abcdef" for ch in simulation_id.lower()):
            raise HTTPException(404, "Unknown simulation")
        entry = dict(injected_simulation_registry.get(simulation_id, {}))
        artifact_dir = Path(entry.get("artifact_dir", Path.cwd() / "research_runs" / "injected_timeline" / simulation_id)).resolve()
        allowed_root = (Path.cwd() / "research_runs" / "injected_timeline").resolve()
        try:
            artifact_dir.relative_to(allowed_root)
        except ValueError:
            raise HTTPException(404, "Unknown simulation")
        if not entry and not artifact_dir.is_dir():
            raise HTTPException(404, "Unknown simulation")
        status_file = artifact_dir / "simulation_status.json"
        summary_file = artifact_dir / "summary.json"
        if status_file.is_file():
            try:
                entry.update(json.loads(status_file.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
        if summary_file.is_file():
            try:
                entry["summary"] = json.loads(summary_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        if artifact_dir.is_dir():
            entry["artifact_dir"] = str(artifact_dir.relative_to(Path.cwd().resolve()))
            entry["artifacts"] = [
                {"path": p.relative_to(Path.cwd().resolve()).as_posix(), "size_bytes": p.stat().st_size}
                for p in sorted(artifact_dir.rglob("*"))
                if p.is_file() and not p.is_symlink() and p.name not in {"simulation.sqlite-wal", "simulation.sqlite-shm"}
            ]
        entry.setdefault("simulation_id", simulation_id)
        return entry

    @app.get("/api/simulation/injected/{simulation_id}/report")
    async def injected_simulation_report(simulation_id: str):
        state = await injected_simulation_status(simulation_id)
        base = (Path.cwd() / "research_runs" / "injected_timeline" / simulation_id).resolve()
        report_path = (base / "report.md").resolve()
        try:
            report_path.relative_to(base)
        except ValueError:
            raise HTTPException(404, "Report not found")
        if not report_path.is_file():
            return {"simulation_id": simulation_id, "status": state.get("status"), "report": None}
        return {"simulation_id": simulation_id, "status": state.get("status"), "report": report_path.read_text(encoding="utf-8")}

    # ---------------- replay control endpoints ----------------
    @app.post("/api/replay/start")
    async def replay_start(body: StartRequest | None = None):
        if replay.state in ("RUNNING", "PAUSED"):
            raise HTTPException(409, f"Replay already {replay.state}")
        if replay.task is not None and not replay.task.done():
            raise HTTPException(409, "Previous replay is still shutting down")
        if body and body.speed is not None:
            if body.speed not in ReplayState.SPEED_DELAYS:
                raise HTTPException(400, f"Unsupported speed {body.speed}")
            replay.speed = float(body.speed)
        replay.reset_for_new_run()
        replay.run_id = None
        replay.state = "RUNNING"
        replay.task = asyncio.create_task(run_pipeline(max_windows=None))
        return {"ok": True, "state": replay.state, "speed": replay.speed}

    @app.post("/api/replay/pause")
    async def replay_pause():
        if replay.state != "RUNNING":
            raise HTTPException(409, f"Cannot pause from {replay.state}")
        replay.pause()
        replay.state = "PAUSED"
        await _broadcast_status()
        return {"ok": True, "state": replay.state}

    @app.post("/api/replay/resume")
    async def replay_resume():
        if replay.state != "PAUSED":
            raise HTTPException(409, f"Cannot resume from {replay.state}")
        replay.resume()
        replay.state = "RUNNING"
        await _broadcast_status()
        return {"ok": True, "state": replay.state}

    @app.post("/api/replay/stop")
    async def replay_stop():
        if replay.state not in ("RUNNING", "PAUSED"):
            raise HTTPException(409, f"Cannot stop from {replay.state}")
        replay.request_stop()
        replay.state = "STOPPED"
        await _broadcast_status()
        return {"ok": True, "state": replay.state}

    @app.post("/api/replay/reset")
    async def replay_reset():
        if replay.state in ("RUNNING", "PAUSED"):
            raise HTTPException(409, "Stop the current replay first")
        replay.state = "IDLE"
        replay.run_id = None
        replay.n_processed = 0
        replay._stop_flag.clear()
        replay._pause_event.set()
        await _broadcast_status()
        return {"ok": True, "state": replay.state}

    @app.get("/api/replay/status")
    async def replay_status():
        return {
            "state": replay.state,
            "run_id": replay.run_id,
            "speed": replay.speed,
            "processed_events": replay.n_processed,
        }

    @app.post("/api/replay/speed")
    async def replay_set_speed(body: SpeedRequest):
        if body.speed not in ReplayState.SPEED_DELAYS:
            raise HTTPException(400, f"Unsupported speed {body.speed}")
        replay.speed = float(body.speed)
        await _broadcast_status()
        return {"ok": True, "speed": replay.speed}

    # No @app.on_event("startup"); the user must press START.

    # BEGIN COMPARATIVE SOCIAL OBSERVATORY ROUTES v1.5.0
    from app.dual_society.api import mount_dual_society_routes
    mount_dual_society_routes(app)
    # END COMPARATIVE SOCIAL OBSERVATORY ROUTES v1.5.0
    return app
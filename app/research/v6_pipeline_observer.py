"""Non-invasive observer wrapper that instruments an existing Pipeline instance.

It wraps the normalized-event iterator passed to ReplayEngine, then records
per-window advanced graph metrics and deterministic agent-role sidecars. It does
not modify frozen app/pipeline.py, the frozen SNA metrics, or the production DB.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "to_dict"):
        try:
            return value.to_dict()
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    return str(value)


class PipelineObserver:
    """Observe, rather than reimplement, the frozen Pipeline execution path."""
    def __init__(self, *, community_refresh_every: int = 100, capture_event_rows: bool = False, community_algorithm: str = "louvain"):
        self.community_algorithm = str(community_algorithm).lower()
        self.community_refresh_every = max(1, int(community_refresh_every))
        self.capture_event_rows = bool(capture_event_rows)
        self.events = 0
        self.started = None
        self.ended = None
        self.event_update_latency_ms: list[float] = []
        self.event_rows: list[dict[str, Any]] = []
        self.window_rows: list[dict[str, Any]] = []
        self.role_rows: list[dict[str, Any]] = []
        self._stream_state = None
        self._community_tracker = None

    def _observe_events(self, events):
        from datetime import datetime, timezone
        try:
            from app.sna.incremental_metrics import IncrementalSNAState
            self._stream_state = IncrementalSNAState()
        except Exception:
            self._stream_state = None
        try:
            from app.sna.incremental_communities import IncrementalCommunityTracker
            self._community_tracker = IncrementalCommunityTracker(refresh_every=self.community_refresh_every, algorithm=self.community_algorithm)
        except Exception:
            self._community_tracker = None
        for event in events:
            tick = time.perf_counter()
            if self.started is None:
                self.started = tick
            self.events += 1
            stream_metrics = None
            community_metrics = None
            ts = getattr(event, "timestamp", None)
            received_at = datetime.now(timezone.utc)
            if self._stream_state is not None and ts is not None:
                try:
                    stream_metrics = self._stream_state.update(
                        getattr(event, "source_node", ""), getattr(event, "target_node", ""),
                        ts, received_at=received_at,
                    )
                except Exception:
                    stream_metrics = None
            if self._community_tracker is not None:
                try:
                    community_metrics = self._community_tracker.update(
                        getattr(event, "source_node", ""), getattr(event, "target_node", ""),
                        weight=float(getattr(event, "weight", 1.0) or 1.0),
                    )
                except Exception:
                    community_metrics = None
            elapsed_ms = max(0.0, (time.perf_counter() - tick) * 1000.0)
            self.event_update_latency_ms.append(elapsed_ms)
            self.ended = time.perf_counter()
            if self.capture_event_rows:
                self.event_rows.append({
                    "event_index": self.events,
                    "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                    "source_node": str(getattr(event, "source_node", "")),
                    "target_node": str(getattr(event, "target_node", "")),
                    "update_latency_ms": elapsed_ms,
                    "incremental_metrics": json.dumps(_jsonable(stream_metrics), sort_keys=True),
                    "community_metrics": json.dumps(_jsonable(community_metrics), sort_keys=True),
                })
            yield event

    @staticmethod
    def _graph_metrics(graph: nx.Graph) -> dict[str, Any]:
        import networkx as nx
        from app.sna.advanced_metrics import compute_advanced_metrics
        from app.sna.extended_metrics import compute_network_metrics_extended
        extended = compute_network_metrics_extended(graph, {})
        bridge_available = graph.number_of_nodes() <= 5000
        bridges = None
        if bridge_available:
            undirected = graph.to_undirected(as_view=False) if graph.is_directed() else graph.copy()
            undirected.remove_edges_from(list(nx.selfloop_edges(undirected)))
            try:
                bridges = int(sum(1 for _ in nx.bridges(undirected)))
            except Exception:
                bridge_available = False
        return {
            "advanced_metrics": extended.get("advanced_structure_metrics", compute_advanced_metrics(graph)),
            "bridge_count": bridges,
            "bridge_metrics_available": bool(bridge_available),
            "bridge_metric_note": "exact bridges on undirected view; omitted above 5000 nodes or if NetworkX fails",
        }

    @staticmethod
    def _run_roles(result) -> dict[str, Any]:
        from app.agent.agent_roles import InvestigatorAgent, PolicyAgent, AuditorAgent
        fv = result.feature_vector
        numeric = dict(getattr(fv, "scalars", {}) or {})
        candidates = []
        node_deltas = getattr(fv, "node_deltas", {}) or {}
        for entries in node_deltas.values():
            for item in entries or []:
                if item.get("node") is not None:
                    candidates.append(str(item["node"]))
        investigator = InvestigatorAgent().investigate(int(result.window_id), numeric, candidates=candidates)
        conf = float(getattr(investigator, "confidence", 0.0))
        policy = PolicyAgent().decide(str(getattr(result.risk, "risk_level", "unknown")), conf, human_approval_required=True)
        mitigation_obj = getattr(result, "mitigation", None)
        mitigation_row = _jsonable(mitigation_obj)
        if not isinstance(mitigation_row, dict):
            mitigation_row = {}
        cf_payload = {
            "cf_evaluated": getattr(mitigation_obj, "cf_evaluated", mitigation_row.get("cf_evaluated", mitigation_row.get("counterfactual_evaluated", False))),
            "baseline_score": getattr(mitigation_obj, "baseline_score", mitigation_row.get("baseline_score")),
            "counterfactual_score": getattr(mitigation_obj, "counterfactual_score", mitigation_row.get("counterfactual_score")),
        }
        counterfactual_audit = AuditorAgent().audit_counterfactual(cf_payload)
        return {
            "window_id": int(result.window_id),
            "investigator": _jsonable(investigator),
            "policy_recommendation": _jsonable(policy),
            "auditor_counterfactual_sidecar": _jsonable(counterfactual_audit),
            "raw_mitigation_accepted": bool(mitigation_row.get("accepted", getattr(mitigation_obj, "accepted", False))),
            "strict_cf_verified": False,
            "strict_cf_note": "strict acceptance is computed from full action, CF score reduction, evaluation flag and mitigation_score in the dedicated artifact audit; this sidecar lacks enough fields to infer it",
            "advisory_only": True,
            "human_approval_required": True,
            "executed": False,
            "rl_trained": False,
            "evidence_semantics": "heuristic feature ranking and candidate node deltas; not intent inference, calibrated confidence, or observed harm",
        }

    def run(self, pipeline, *, max_windows: int | None, output_dir: str | Path) -> dict[str, Any]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        original_replay = pipeline.replay.replay
        # Assignment at the instance level avoids changing the frozen ReplayEngine class.
        pipeline.replay.replay = lambda events: original_replay(self._observe_events(events))
        started = time.perf_counter()
        try:
            for result in pipeline.run(max_windows=max_windows):
                win_started = time.perf_counter()
                graph = result.snapshot.graph
                advanced = self._graph_metrics(graph)
                metrics = {
                    "window_id": int(result.window_id), "event_count": int(getattr(result.snapshot, "event_count", 0)),
                    "num_nodes": int(graph.number_of_nodes()), "num_edges": int(graph.number_of_edges()),
                    "density": float(nx.density(graph)) if graph.number_of_nodes() > 1 else 0.0,
                    "risk_level": str(getattr(result.risk, "risk_level", "unknown")),
                    "risk_score": _jsonable(getattr(result.risk, "risk_score", None)),
                    "anomaly_score": _jsonable(getattr(result.anomaly_event, "score", None)),
                    "raw_mitigation_accepted": bool(getattr(result.mitigation, "accepted", False)),
                    "counterfactual_evaluated": bool(getattr(result.mitigation, "cf_evaluated", False)),
                    "pipeline_window_wall_ms": max(0.0, (time.perf_counter() - win_started) * 1000.0),
                    **{f"advanced_{k}": _jsonable(v) for k, v in advanced["advanced_metrics"].items()},
                    "bridge_count": advanced["bridge_count"],
                    "bridge_metrics_available": advanced["bridge_metrics_available"],
                }
                self.window_rows.append(metrics)
                try:
                    self.role_rows.append(self._run_roles(result))
                except Exception as exc:
                    self.role_rows.append({"window_id": int(result.window_id), "status": "role_sidecar_failed", "error": f"{type(exc).__name__}: {exc}", "advisory_only": True})
        finally:
            pipeline.replay.replay = original_replay
        elapsed = max(0.0, time.perf_counter() - started)
        pd.DataFrame(self.window_rows).to_csv(out / "pipeline_window_metrics.csv", index=False)
        pd.DataFrame(self.role_rows).to_json(out / "agent_role_sidecar.jsonl", orient="records", lines=True)
        if self.capture_event_rows:
            pd.DataFrame(self.event_rows).to_csv(out / "pipeline_event_metrics.csv", index=False)
        lat = sorted(self.event_update_latency_ms)
        def percentile(q):
            if not lat: return None
            return float(np.quantile(np.asarray(lat, dtype=float), q))
        summary = {
            "status": "complete" if self.window_rows else "empty_run",
            "windows_observed": len(self.window_rows), "events_observed": self.events,
            "wall_elapsed_seconds": elapsed,
            "events_per_second_observed": self.events / elapsed if elapsed > 0 else None,
            "event_observer_latency_ms": {"mean": float(statistics.fmean(lat)) if lat else None, "p50": percentile(.5), "p95": percentile(.95), "p99": percentile(.99)},
            "community_tracker": self._community_tracker.summary() if self._community_tracker is not None else {"status": "unavailable"},
            "measurement_scope": "same-process pipeline replay observer; not production Kafka/Flink throughput or source-event arrival latency",
            "pipeline_modified": False, "frozen_baseline_db_written": bool(getattr(pipeline, "persist", True)),
            "agent_role_sidecar": "deterministic advisory sidecar; executed=False, RL absent, human approval required",
            "artifacts": ["pipeline_window_metrics.csv", "agent_role_sidecar.jsonl"] + (["pipeline_event_metrics.csv"] if self.capture_event_rows else []),
        }
        (out / "pipeline_observer_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return summary


# numpy is imported here rather than at module import, keeping the wrapper's
# dependencies and import behavior explicit.
import numpy as np

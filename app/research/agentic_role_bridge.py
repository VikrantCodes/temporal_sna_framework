"""Non-destructive role-trace bridge for divergent LocalAgenticEvaluator versions.

Adds Investigator/Policy/Auditor sidecar output after the existing evaluator run;
does not replace the core detector, LLM decision, mitigation, or frozen baseline.
"""
from __future__ import annotations

import functools
import inspect
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def _safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            return _safe(value.item())
        except Exception:
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _write_json(artifacts, name: str, payload: dict) -> None:
    writer = getattr(artifacts, "write_json", None)
    if callable(writer):
        writer(name, _safe(payload), "agentic")
        return
    root = getattr(artifacts, "run_dir", None)
    if root is not None:
        target = Path(root) / "agentic" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_frame(artifacts, name: str, rows: list[dict]) -> None:
    import pandas as pd
    writer = getattr(artifacts, "write_dataframe", None)
    frame = pd.DataFrame(rows)
    if callable(writer):
        writer(name, frame, "agentic")
        return
    root = getattr(artifacts, "run_dir", None)
    if root is not None:
        target = Path(root) / "agentic" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target, index=False)


def _role_run(evaluator, bound: inspect.BoundArguments, summary: dict) -> dict:
    from app.agent.agent_roles import InvestigatorAgent, PolicyAgent, AuditorAgent

    features = list(bound.arguments.get("feature_vectors") or [])
    events = list(bound.arguments.get("events") or [])
    risks = list(bound.arguments.get("risks") or [])
    labels = bound.arguments.get("labels")
    test_idx = bound.arguments.get("test_idx")
    sample_size = max(0, int((getattr(evaluator, "config", {}) or {}).get("sample_size", 24)))
    indices: list[int] = []
    sample_roles: dict[int, str] = {}
    annotations = {}
    chooser = getattr(type(evaluator), "_choose_indices", None)
    annotation_loader = getattr(type(evaluator), "_load_benchmark_annotations", None)
    try:
        if callable(annotation_loader):
            annotations = annotation_loader(getattr(evaluator, "artifacts", None)) or {}
        if callable(chooser) and labels is not None and test_idx is not None:
            result = chooser(events, labels, test_idx, sample_size, annotations=annotations)
            indices, sample_roles = result
        elif test_idx is not None:
            indices = [int(i) for i in list(test_idx)[:sample_size]]
        else:
            indices = list(range(min(len(features), sample_size)))
    except Exception as exc:
        summary["agent_roles_selection_warning"] = f"{type(exc).__name__}: {exc}"
        indices = list(range(min(len(features), sample_size)))

    investigator = InvestigatorAgent()
    policy = PolicyAgent()
    auditor = AuditorAgent()
    rows: list[dict[str, Any]] = []
    policy_counts: Counter[str] = Counter()
    auditor_counts: Counter[str] = Counter()
    for idx in sorted(set(i for i in indices if 0 <= i < len(features))):
        fv = features[idx]
        event = events[idx] if idx < len(events) else None
        risk = risks[idx] if idx < len(risks) else None
        wid = int(getattr(fv, "window_id", getattr(event, "window_id", idx)))
        node_deltas = getattr(fv, "node_deltas", {}) or {}
        candidates = set()
        for entries in node_deltas.values():
            for entry in entries or []:
                if isinstance(entry, dict) and entry.get("node") is not None:
                    candidates.add(str(entry["node"]))
        scalars = getattr(fv, "scalars", {}) or {}
        investigation = investigator.investigate(wid, dict(scalars), candidates=candidates)
        risk_level = str(getattr(risk, "risk_level", "unknown") or "unknown").lower()
        risk_score = getattr(risk, "risk_score", None)
        try:
            if risk_level in {"low", "medium", "high", "critical"}:
                recommendation = policy.decide(risk_level, investigation.confidence, human_approval_required=True)
            else:
                recommendation = {
                    "status": "blocked_unknown_risk_level", "reported_risk_level": risk_level,
                    "executed": False, "requires_human_approval": True,
                }
        except Exception as exc:
            # Older advanced-actions APIs differ; use the stable advisory ladder as a fallback.
            try:
                from app.mitigation.escalation_ladder import recommend_escalation
                recommendation = recommend_escalation(risk_score, persistent_windows=1)
                recommendation["compatibility_fallback"] = True
            except Exception as fallback_exc:
                recommendation = {"status": "recommendation_error", "error": f"{type(exc).__name__}: {exc}; fallback={type(fallback_exc).__name__}: {fallback_exc}", "executed": False, "requires_human_approval": True}
        audit = auditor.audit_counterfactual(None)
        policy_action = str(recommendation.get("action", recommendation.get("recommended_action", recommendation.get("tier", recommendation.get("status", "unknown")))))
        audit_status = str(audit.get("status", "unknown"))
        policy_counts[policy_action] += 1
        auditor_counts[audit_status] += 1
        role_trace = {
            "investigator": {
                "window_id": investigation.window_id,
                "evidence_summary": investigation.evidence_summary,
                "target_candidates": investigation.target_candidates,
                "confidence": investigation.confidence,
                "confidence_semantics": "heuristic_uncalibrated_not_a_probability",
                "limitations": investigation.limitations,
            },
            "policy_recommendation": recommendation,
            "auditor": audit,
            "role_policy": "advisory_only_no_external_actions",
            "reinforcement_learning_trained": False,
        }
        rows.append({
            "window_id": wid,
            "sample_index": idx,
            "sample_role": sample_roles.get(idx, "unspecified"),
            "label": int(labels[idx]) if labels is not None and idx < len(labels) else None,
            "risk_level": risk_level,
            "risk_score": _safe(risk_score),
            "investigation": _safe(role_trace["investigator"]),
            "policy_recommendation": _safe(recommendation),
            "auditor": _safe(audit),
            "agent_roles": _safe(role_trace),
            "executed": False,
            "requires_human_approval": True,
            "reinforcement_learning_trained": False,
            "causal_claim_allowed": False,
        })

    agent_stats = summary.get("agent_stats", {}) if isinstance(summary, dict) else {}
    role_summary = {
        "enabled": True,
        "integration": "post-evaluator advisory role sidecar",
        "sampled_role_decisions": len(rows),
        "investigator_rows": len(rows),
        "policy_rows": len(rows),
        "auditor_rows": len(rows),
        "policy_recommendation_counts": dict(policy_counts),
        "auditor_status_counts": dict(auditor_counts),
        "policy_actions_executed": 0,
        "external_actions_executed": 0,
        "requires_human_approval": True,
        "reinforcement_learning_trained": False,
        "causal_claim_allowed": False,
        "trace_csv": "agentic/agent_role_trace.csv",
        "limitations": [
            "Role outputs are deterministic advisory sidecars, not a trained multi-agent system or RL loop.",
            "No platform action is executed by this bridge.",
            "Auditor harm reduction is blocked without a valid counterfactual result or observed outcomes.",
        ],
        "lm_studio_run_evidence": {
            "llm_calls": agent_stats.get("llm_calls"),
            "llm_success": agent_stats.get("llm_success"),
            "fallback": agent_stats.get("fallback"),
            "successful_local_inference_observed": bool(agent_stats.get("llm_success", 0) > 0),
        },
    }
    _write_frame(evaluator.artifacts, "agent_role_trace.csv", rows)
    summary["agent_roles"] = role_summary
    summary["inference_trace"] = {
        "llm_calls": agent_stats.get("llm_calls", 0),
        "llm_success": agent_stats.get("llm_success", 0),
        "fallback_count": agent_stats.get("fallback", 0),
        "successful_local_inference_observed": bool(agent_stats.get("llm_success", 0) > 0),
        "last_call_trace": (agent_stats.get("llm_health", {}) or {}).get("last_inference_trace") if isinstance(agent_stats.get("llm_health", {}), dict) else None,
        "trace_source": "MonitoringAgent.stats(); a successful standalone probe does not prove a research inference call",
    }
    _write_json(evaluator.artifacts, "agent_roles_summary.json", role_summary)
    _write_json(evaluator.artifacts, "agentic_summary.json", summary)
    return summary


def install_agentic_role_bridge(evaluator_cls) -> None:
    """Wrap the divergent local evaluator without replacing its source body."""
    if getattr(evaluator_cls, "_v13_role_bridge_installed", False):
        return
    original = evaluator_cls.run

    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        summary = original(self, *args, **kwargs)
        if not isinstance(summary, dict):
            summary = {"original_summary": _safe(summary)}
        if isinstance(summary.get("agent_roles"), dict) and summary["agent_roles"].get("sampled_role_decisions", 0) and summary["agent_roles"].get("enabled"):
            return summary
        try:
            bound = inspect.signature(original).bind_partial(self, *args, **kwargs)
            result = _role_run(self, bound, summary)
        except Exception as exc:
            # Fail closed in the evidence summary, but don't conceal original run success.
            summary["agent_roles"] = {
                "enabled": False,
                "status": "role_sidecar_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "policy_actions_executed": 0,
                "causal_claim_allowed": False,
            }
            _write_json(self.artifacts, "agent_roles_summary.json", summary["agent_roles"])
            _write_json(self.artifacts, "agentic_summary.json", summary)
            result = summary
        return result

    evaluator_cls.run = wrapped
    evaluator_cls._v13_role_bridge_installed = True

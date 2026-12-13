"""
AI Monitoring Agent — adds diagnostic skip flag.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.anomaly.event import AnomalyEvent
from app.risk.risk_assessor import RiskAssessment
from app.agent.action_schema import ActionDecision, VALID_ACTION_TYPES
from app.agent.action_catalog import ACTION_CATALOG
from app.agent.lm_studio_client import LMStudioClient
from app.agent.fallback_policy import decide_fallback
from app.agent.prompts import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text, flags=re.I).replace("```", "").strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*?\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _validate_action_dict(d: dict) -> tuple[bool, str]:
    if not isinstance(d, dict):
        return False, "not_a_dict"
    action = d.get("action")
    if action not in VALID_ACTION_TYPES:
        return False, f"invalid_action:{action}"
    if not isinstance(d.get("targets", []), list):
        return False, "targets_not_list"
    if not isinstance(d.get("parameters", {}), dict):
        return False, "parameters_not_dict"
    try:
        conf = float(d.get("confidence", 0.0))
    except (TypeError, ValueError):
        return False, "confidence_not_float"
    if not (0.0 <= conf <= 1.0):
        return False, "confidence_out_of_range"
    return True, ""


class MonitoringAgent:
    def __init__(self, config: dict | None = None):
        config = config or {}
        self.enabled = bool(config.get("enabled", True))
        self.require_llm = bool(config.get("require_llm", False))
        # NEW: diagnostic bypass
        self.diagnostic_skip_llm = bool(config.get("diagnostic_skip_llm", False))

        lm_cfg = dict(config.get("lm_studio", {}))
        # If diagnostics requested, force-disable LLM regardless of lm_studio.enabled
        if self.diagnostic_skip_llm:
            lm_cfg["enabled"] = False
        self.llm = LMStudioClient(lm_cfg)

        self.n_llm_calls = 0
        self.n_llm_success = 0
        self.n_fallback = 0

    # ------------------------------------------------------------------
    def _evidence(self, event, risk, node_deltas) -> dict:
        return {
            "window_id": event.window_id,
            "anomaly_score": round(event.score, 4),
            "risk_level": risk.risk_level,
            "risk_score": round(risk.risk_score, 4),
            "sources": event.sources,
            "top_features": event.top_features[:8],
            "top_node_deltas": {k: v[:5] for k, v in (node_deltas or {}).items()},
            "risk_factors": risk.factors,
            "risk_explanation": risk.explanation,
        }

    # ------------------------------------------------------------------
    def decide(
        self,
        event: AnomalyEvent,
        risk: RiskAssessment,
        node_deltas: dict[str, list[dict[str, Any]]] | None = None,
    ) -> ActionDecision:

        if not self.enabled:
            self.n_fallback += 1
            return decide_fallback(event, risk, node_deltas)

        # --- diagnostic: skip LLM entirely ---
        if self.diagnostic_skip_llm or not self.llm.enabled:
            self.n_fallback += 1
            return decide_fallback(event, risk, node_deltas)

        evidence = self._evidence(event, risk, node_deltas)
        user_prompt = build_user_prompt(evidence)

        self.n_llm_calls += 1
        raw = self.llm.chat(SYSTEM_PROMPT, user_prompt)

        if raw:
            obj = _extract_json(raw)
            if obj is not None:
                ok, reason = _validate_action_dict(obj)
                if ok:
                    self.n_llm_success += 1
                    return ActionDecision(
                        window_id=event.window_id,
                        action=obj["action"],
                        targets=list(obj.get("targets", [])),
                        parameters=dict(obj.get("parameters", {})),
                        reason=str(obj.get("reason", ""))[:300],
                        confidence=float(obj.get("confidence", 0.0)),
                        source="lm_studio",
                    )
                logger.info(f"[Agent] LLM output rejected: {reason}")

        if self.require_llm:
            raise RuntimeError("LLM unavailable and require_llm=True")
        self.n_fallback += 1
        return decide_fallback(event, risk, node_deltas)

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "diagnostic_skip_llm": self.diagnostic_skip_llm,
            "llm_calls": self.n_llm_calls,
            "llm_success": self.n_llm_success,
            "fallback": self.n_fallback,
            "llm_health": self.llm.health(),
        }
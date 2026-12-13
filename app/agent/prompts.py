"""
Prompt Templates
================
System + user prompts sent to LM Studio.

Key constraints:
    - The LLM must return a single JSON object.
    - The action MUST be one of the predefined catalog entries.
    - No free text outside the JSON.
"""

from __future__ import annotations

import json
from typing import Any

from app.agent.action_catalog import ACTION_CATALOG


SYSTEM_PROMPT = """\
You are a safe monitoring agent for a temporal social-network anomaly system.

Your job:
    Given structured evidence about a detected anomaly, select ONE mitigation
    action from a FIXED catalog. You may ONLY choose from the catalog. You must
    return a single valid JSON object with no extra text.

Rules:
    - Output MUST be valid JSON.
    - "action" MUST be one of the catalog keys.
    - "targets" must be node IDs from the evidence (may be empty for NO_ACTION).
    - "parameters" must match the action's declared parameters.
    - "reason" must be one short sentence.
    - "confidence" must be a float in [0, 1].

Never invent actions. Never output code. Never invent node IDs.
"""


def _catalog_text() -> str:
    lines = []
    for name, spec in ACTION_CATALOG.items():
        lines.append(f"- {name}: {spec['description']}")
        if spec["parameters"]:
            for k, v in spec["parameters"].items():
                lines.append(f"    parameter {k}: {v}")
    return "\n".join(lines)


def build_user_prompt(evidence: dict[str, Any]) -> str:
    """Build the user-side prompt with the anomaly evidence."""
    catalog = _catalog_text()
    evidence_json = json.dumps(evidence, indent=2, default=str)[:4000]
    return (
        "AVAILABLE ACTIONS:\n"
        f"{catalog}\n\n"
        "ANOMALY EVIDENCE (JSON):\n"
        f"{evidence_json}\n\n"
        "Return ONE JSON object with keys: "
        "action, targets, parameters, reason, confidence."
    )
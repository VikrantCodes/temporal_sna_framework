#!/usr/bin/env python3
"""Probe the LM Studio agent call exactly as the research agent makes it.

Usage (from the project root, venv active):
    python lm_probe.py                                   # default model, max_tokens 300 and 1500
    python lm_probe.py google/gemma-4-12b-qat 300 1500   # explicit model + token limits

Read-only: sends the real SYSTEM_PROMPT/build_user_prompt with dummy evidence
and reports why the agent would accept or reject the reply. Touches no project files.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

from app.agent.action_schema import VALID_ACTION_TYPES  # noqa: F401  (import check)
from app.agent.monitoring_agent import _extract_json, _validate_action_dict
from app.agent.prompts import SYSTEM_PROMPT, build_user_prompt

BASE_URL = "http://127.0.0.1:1234"


def probe(model: str, max_tokens: int, timeout: float = 180.0) -> None:
    evidence = {
        "window_id": 500,
        "anomaly_score": 0.91,
        "risk_level": "high",
        "risk_score": 0.72,
        "sources": ["zscore", "ewma"],
        "top_features": [{"feature": "edge_count", "z": 6.1}],
        "top_node_deltas": {"degree": [{"node": "123", "delta": 40}, {"node": "456", "delta": 31}]},
        "risk_factors": {"persistence": 2},
        "risk_explanation": "dummy evidence for probe",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(evidence)},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    print("=" * 70)
    print(f"model={model}  max_tokens={max_tokens}")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(f"HTTP error {e.code}: {e.reason}\n{e.read().decode('utf-8', 'replace')[:500]}")
        return
    except Exception as e:  # connection refused, timeout, bad JSON
        print(f"REQUEST FAILED: {type(e).__name__}: {e}")
        return
    print(f"latency: {time.perf_counter() - t0:.1f}s")

    choices = data.get("choices") or []
    if not choices:
        print("RESULT: empty 'choices' -> agent gets None -> RuntimeError")
        print(json.dumps(data, indent=2)[:800])
        return
    ch = choices[0]
    msg = ch.get("message", {}) or {}
    content = msg.get("content")
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    print(f"finish_reason: {ch.get('finish_reason')}")
    print(f"usage: {data.get('usage')}")
    print(f"message keys: {sorted(msg.keys())}")
    print(f"content length: {len(content) if content else 0}")
    print(f"reasoning length: {len(reasoning) if reasoning else 0}")
    print(f"content (first 600 chars): {content[:600]!r}" if content else "content: EMPTY")

    if not content:
        print("RESULT: EMPTY content -> agent treats as unavailable -> RuntimeError")
        return
    obj = _extract_json(content)
    if obj is None:
        print("RESULT: content is not parseable JSON (truncated, prose, or nested-brace regex) -> RuntimeError")
        return
    ok, reason = _validate_action_dict(obj)
    print(f"RESULT: parsed JSON; valid={ok} {reason}")
    print(json.dumps(obj, indent=2)[:500])


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-4-12b-qat"
    limits = [int(x) for x in sys.argv[2:]] or [300, 1500]
    for n in limits:
        probe(model, n)
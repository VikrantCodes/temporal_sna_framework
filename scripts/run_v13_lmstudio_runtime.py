#!/usr/bin/env python3
"""Explicitly load and verify a local LM Studio chat model; save a truthful trace."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

DEFAULT_MODEL = "qwen3.5-2b"


def _get_json(url, timeout):
    req = Request(url, headers={"Accept": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
        return r.status, json.loads(body) if body else {}


def _post_json(url, payload, timeout):
    req = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
        return r.status, json.loads(body) if body else {}


def _content(message):
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str): return content.strip()
    if isinstance(content, list):
        return "".join(str(x.get("text", "")) for x in content if isinstance(x, dict)).strip()
    return ""


def _loaded_by_cli(model, timeout=20):
    try:
        p = subprocess.run(["lms", "ps"], text=True, capture_output=True, timeout=timeout, check=False)
        text = (p.stdout or "") + "\n" + (p.stderr or "")
        # lms ps lists loaded instances. Match exact model text; don't use /v1/models as loaded evidence.
        return p.returncode == 0 and model.lower() in text.lower() and "No models are currently loaded" not in text, text[-3000:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _load_model(model, context_length, timeout):
    # Omit --gpu: LM Studio chooses an appropriate offload. In particular, don't pass --gpu auto;
    # some installed CLI versions accept only max/off/a numeric ratio.
    cmd = ["lms", "load", model, "--context-length", str(context_length)]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, check=False)
    return {"command": cmd, "returncode": proc.returncode, "stdout": (proc.stdout or "")[-3000:], "stderr": (proc.stderr or "")[-3000:]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:1234")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Must match an LM Studio model key shown by lms ls")
    ap.add_argument("--context-length", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--load-if-needed", action="store_true", help="Run lms load if lms ps shows this model is not loaded")
    ap.add_argument("--output", default="research_runs/lmstudio_runtime_probe_v13/trace.json")
    a = ap.parse_args(argv)
    base = a.base_url.rstrip("/")
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    trace = {
        "schema_version": "temporal_sna_lmstudio_runtime_trace_v1.3",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base, "model_id_requested": a.model,
        "project_data_sent": False, "local_only": base.startswith("http://127.0.0.1:") or base.startswith("http://localhost:") or base.startswith("http://[::1]:"),
        "loaded_before_test": False, "load_attempt": None, "loaded_after_test": False,
        "inference_success": False, "status": "blocked", "attempts": [],
        "response_text": None, "latency_ms": None, "error": None,
    }
    start = time.perf_counter()
    try:
        if not trace["local_only"]:
            raise RuntimeError("Refusing non-loopback URL; this probe is local-only")
        # Verify API is alive and requested ID is advertised before attempting load.
        status, model_list = _get_json(base + "/v1/models", min(a.timeout, 20))
        advertised = [str(x.get("id")) for x in model_list.get("data", []) if isinstance(x, dict) and x.get("id")]
        trace["models_http_status"] = status
        trace["advertised_model_ids"] = advertised
        if a.model not in advertised:
            raise RuntimeError(f"Requested model {a.model!r} is not advertised by /v1/models; choose an exact key from lms ls and /v1/models")
        loaded, ps_text = _loaded_by_cli(a.model)
        trace["loaded_before_test"] = loaded
        trace["lms_ps_before"] = ps_text
        if not loaded and a.load_if_needed:
            trace["load_attempt"] = _load_model(a.model, a.context_length, max(a.timeout, 180))
            if trace["load_attempt"]["returncode"] != 0:
                raise RuntimeError("lms load failed; see load_attempt stdout/stderr in trace")
            loaded, ps_text = _loaded_by_cli(a.model)
        trace["loaded_after_test"] = bool(loaded)
        trace["lms_ps_after"] = ps_text
        if not loaded:
            trace["status"] = "blocked_model_not_loaded"
            trace["error"] = "No loaded instance was confirmed by lms ps. Re-run with --load-if-needed or run: lms load qwen3.5-2b --context-length 4096"
            raise RuntimeError(trace["error"])
        endpoint = base + "/v1/chat/completions"
        canary = "TEMPORAL_SNA_LMSTUDIO_OK"
        attempts = [
            {"model": a.model, "messages": [{"role":"system","content":"You are a concise assistant. Do not show chain-of-thought or internal reasoning. Reply only with the exact requested text."},{"role":"user","content":f"Return exactly this string and nothing else: {canary}"}], "temperature": 0, "max_tokens": 128, "stream": False, "chat_template_kwargs": {"enable_thinking": False}},
            {"model": a.model, "messages": [{"role":"system","content":"Return only the final answer, no reasoning."},{"role":"user","content":f"{canary}\n/no_think"}], "temperature": 0, "max_tokens": 256, "stream": False},
        ]
        errors = []
        for ix, payload in enumerate(attempts, 1):
            t0 = time.perf_counter()
            info = {"attempt": ix, "max_tokens": payload["max_tokens"], "thinking_disabled_hint": bool(payload.get("chat_template_kwargs")), "http_status": None, "finish_reason": None, "content_characters": 0, "reasoning_characters": 0, "valid_canary": False, "error": None}
            try:
                chat_status, body = _post_json(endpoint, payload, a.timeout)
                choices = body.get("choices") or []
                if not choices: raise ValueError("empty_choices")
                choice = choices[0] if isinstance(choices[0], dict) else {}
                message = choice.get("message") or {}
                answer = _content(message)
                reasoning = message.get("reasoning_content") if isinstance(message.get("reasoning_content"), str) else ""
                finish = choice.get("finish_reason")
                info.update({"http_status": chat_status, "finish_reason": finish, "content_characters": len(answer), "reasoning_characters": len(reasoning), "valid_canary": canary in answer})
                if not answer:
                    raise ValueError(f"empty assistant content (finish_reason={finish!r}, reasoning_characters={len(reasoning)})")
                if finish == "length":
                    raise ValueError("response terminated at max token length")
                if canary not in answer:
                    raise ValueError("non-empty response failed canary validation")
                trace.update({"inference_success": True, "status": "runtime_verified", "response_text": answer[:500], "finish_reason": finish, "latency_ms": round((time.perf_counter()-start)*1000, 2)})
                trace["attempts"].append(info)
                break
            except Exception as exc:
                info["error"] = f"{type(exc).__name__}: {exc}"
                errors.append(info["error"])
            info["latency_ms"] = round((time.perf_counter()-t0)*1000, 2)
            trace["attempts"].append(info)
        if not trace["inference_success"]:
            trace["status"] = "inference_invalid_empty_truncated_or_bad_canary"
            trace["error"] = "; ".join(errors)
    except Exception as exc:
        if trace["status"] == "blocked": trace["status"] = "runtime_unavailable_or_failed"
        if not trace.get("error"): trace["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        trace["total_elapsed_ms"] = round((time.perf_counter()-start)*1000, 2)
        out.write_text(json.dumps(trace, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(trace, indent=2))
    print(f"Saved trace: {out}")
    return 0 if trace["status"] == "runtime_verified" else 2

if __name__ == "__main__":
    raise SystemExit(main())

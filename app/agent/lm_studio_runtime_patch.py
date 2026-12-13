"""Runtime patch for LMStudioClient applied only by the non-frozen research bridge.

The frozen app/agent/lm_studio_client.py is not edited. This patch avoids selecting
embedding models, prefers the configured/local Qwen ID deterministically, rejects
empty or truncated assistant messages, and records a sanitized per-call trace.
"""
from __future__ import annotations
import json
import logging
import os
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

log = logging.getLogger(__name__)
PREFERRED_MODELS = (
    "qwen3.5-2b",
    "qwen/qwen3-4b-2507",
    "qwen3.5-4b-mlx",
    "google/gemma-4-e2b",
    "google/gemma-4-e4b",
    "lfm2.5-8b-a1b",
    "google/gemma-4-12b-qat",
)


def choose_model(models, configured="", env_model=""):
    values = [str(x) for x in (models or []) if str(x).strip()]
    non_embedding = [x for x in values if "embedding" not in x.lower() and "nomic-embed" not in x.lower()]
    explicit = str(configured or env_model or "").strip()
    if explicit:
        return explicit if explicit in values else None
    for preferred in PREFERRED_MODELS:
        if preferred in non_embedding:
            return preferred
    return non_embedding[0] if non_embedding else None


def _assistant_content(message):
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts).strip()
    return ""


def _post_json(url, payload, timeout):
    req = Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "replace")
        return int(resp.status), json.loads(raw) if raw else {}


def patch_lm_studio_client(client_cls):
    if getattr(client_cls, "_v13_runtime_patch_installed", False):
        return

    def resolve(self):
        if self._cached_model:
            return self._cached_model
        env_model = os.environ.get("TEMPORAL_SNA_LMSTUDIO_MODEL", "")
        models = self.list_models()
        chosen = choose_model(models, getattr(self, "model", ""), env_model)
        if chosen:
            self._cached_model = chosen
            return chosen
        self._last_error = "no_non_embedding_model_available_or_configured_model_not_advertised"
        return None

    def chat(self, system, user):
        if not getattr(self, "enabled", True):
            return None
        model = self._resolve_model()
        trace = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "endpoint": self.base_url,
            "model_id": model,
            "success": False,
            "attempts": [],
            "latency_ms": None,
            "response_characters": 0,
            "finish_reason": None,
            "error": None,
            "prompt_logged": False,
        }
        start = time.perf_counter()
        if not model:
            self._last_error = self._last_error or "no_non_embedding_model_available"
            trace["error"] = self._last_error
            trace["latency_ms"] = round((time.perf_counter()-start)*1000, 2)
            self._v13_last_trace = trace
            return None
        api_base = self.base_url.rstrip("/")
        if api_base.endswith("/v1"):
            endpoint = api_base + "/chat/completions"
        else:
            endpoint = api_base + "/v1/chat/completions"
        max_tokens = max(256, int(getattr(self, "max_tokens", 300)))
        payloads = [
            {"model": model, "messages": [{"role":"system","content":system},{"role":"user","content":user}], "temperature": float(getattr(self,"temperature",0.0)), "max_tokens": max_tokens, "stream": False, "chat_template_kwargs": {"enable_thinking": False}},
            {"model": model, "messages": [{"role":"system","content":system + "\n\nDo not reveal reasoning. Return only the requested final response."},{"role":"user","content":user + "\n/no_think"}], "temperature": float(getattr(self,"temperature",0.0)), "max_tokens": max(512, max_tokens), "stream": False},
        ]
        last_error = None
        for payload in payloads:
            attempt = {"max_tokens": payload["max_tokens"], "thinking_disabled_hint": bool(payload.get("chat_template_kwargs")), "http_status": None, "finish_reason": None, "content_characters": 0, "reasoning_characters": 0, "error": None}
            t0 = time.perf_counter()
            try:
                status, data = _post_json(endpoint, payload, float(getattr(self,"timeout",30)))
                choices = data.get("choices") or []
                if not choices:
                    raise ValueError("empty_choices")
                choice = choices[0] if isinstance(choices[0], dict) else {}
                message = choice.get("message") or {}
                content = _assistant_content(message)
                reasoning = message.get("reasoning_content") if isinstance(message.get("reasoning_content"), str) else ""
                finish = choice.get("finish_reason")
                attempt.update({"http_status": status, "finish_reason": finish, "content_characters": len(content), "reasoning_characters": len(reasoning or "")})
                if content and finish != "length":
                    self._last_error = ""
                    trace.update({"success": True, "finish_reason": finish, "response_characters": len(content), "latency_ms": round((time.perf_counter()-start)*1000, 2)})
                    trace["attempts"].append(attempt)
                    self._v13_last_trace = trace
                    return content
                if not content:
                    last_error = "empty_assistant_content" if finish != "length" else "empty_assistant_content_finish_reason_length"
                else:
                    last_error = "possibly_truncated_assistant_content_finish_reason_length"
                attempt["error"] = last_error
            except (HTTPError, URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                attempt["error"] = last_error
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                attempt["error"] = last_error
            attempt["latency_ms"] = round((time.perf_counter()-t0)*1000, 2)
            trace["attempts"].append(attempt)
        self._last_error = last_error or "inference_failed_empty_or_truncated_output"
        trace.update({"error": self._last_error, "latency_ms": round((time.perf_counter()-start)*1000, 2)})
        self._v13_last_trace = trace
        log.warning("LM Studio inference failed validation: %s", self._last_error)
        return None

    old_health = client_cls.health
    def health(self):
        result = dict(old_health(self))
        result["selected_model"] = getattr(self, "_cached_model", None)
        result["last_inference_trace"] = getattr(self, "_v13_last_trace", None)
        result["inference_content_validation"] = "non-empty assistant content and finish_reason != length required"
        return result

    client_cls._resolve_model = resolve
    client_cls.chat = chat
    client_cls.health = health
    client_cls._v13_runtime_patch_installed = True

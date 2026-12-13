"""
LM Studio Client
================
Minimal OpenAI-compatible client with diagnostics.
"""

from __future__ import annotations

import json
import logging
import urllib.request
import urllib.error
from typing import Any, Optional

logger = logging.getLogger(__name__)


class LMStudioClient:
    def __init__(self, config: dict | None = None):
        config = config or {}
        self.base_url = str(
            config.get("base_url", "http://127.0.0.1:1234")
        ).rstrip("/")
        self.model = config.get("model", "")
        self.timeout = float(config.get("timeout_seconds", 30))
        self.temperature = float(config.get("temperature", 0.2))
        self.max_tokens = int(config.get("max_tokens", 300))
        self.enabled = bool(config.get("enabled", True))

        self._cached_model: Optional[str] = None
        self._last_error: str = ""

    # ------------------------------------------------------------------
    def list_models(self) -> list[str]:
        try:
            req = urllib.request.Request(f"{self.base_url}/v1/models")
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            return [m.get("id", "") for m in data.get("data", []) if m.get("id")]
        except urllib.error.HTTPError as e:
            self._last_error = f"HTTP {e.code}: {e.reason}"
            return []
        except urllib.error.URLError as e:
            self._last_error = f"URLError: {e.reason}"
            return []
        except Exception as e:
            self._last_error = f"{type(e).__name__}: {e}"
            return []

    # ------------------------------------------------------------------
    def _resolve_model(self) -> Optional[str]:
        if self._cached_model:
            return self._cached_model
        if self.model:
            self._cached_model = self.model
            return self.model
        models = self.list_models()
        if models:
            self._cached_model = models[0]
            return self._cached_model
        return None

    # ------------------------------------------------------------------
    def chat(self, system: str, user: str) -> Optional[str]:
        if not self.enabled:
            return None
        model = self._resolve_model()
        if not model:
            logger.debug(
                f"[LMStudio] No model available ({self._last_error or 'no models loaded'})"
            )
            return None

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                self._last_error = "empty_choices"
                return None
            return choices[0].get("message", {}).get("content", "")
        except urllib.error.HTTPError as e:
            self._last_error = f"HTTP {e.code}: {e.reason}"
            logger.info(f"[LMStudio] chat HTTP {e.code}: {e.reason}")
            return None
        except Exception as e:
            self._last_error = f"{type(e).__name__}: {e}"
            logger.info(f"[LMStudio] chat failed: {self._last_error}")
            return None

    # ------------------------------------------------------------------
    def health(self) -> dict:
        models = self.list_models()
        return {
            "enabled": self.enabled,
            "base_url": self.base_url,
            "model_configured": self.model,
            "models_available": models,
            "available": bool(models),
            "last_error": self._last_error,
        }

    # ------------------------------------------------------------------
    def diagnose(self) -> int:
        """Print a full diagnostic. Returns 0 if healthy, 1 otherwise."""
        print("=" * 70)
        print("LM STUDIO DIAGNOSTIC")
        print("=" * 70)
        print(f"Base URL       : {self.base_url}")
        print(f"Enabled        : {self.enabled}")
        print(f"Model override : {self.model or '(auto)'}")
        print()

        # 1. /v1/models
        print("[1] GET /v1/models ...")
        models = self.list_models()
        if not models:
            print(f"    ❌ {self._last_error}")
            print()
            print("    CHECKLIST:")
            print("      ✓ Is LM Studio running?")
            print("      ✓ Is a model loaded (Qwen 2.5 3B, Gemma 2 2B, Phi-3 Mini)?")
            print("      ✓ Is the Local Server started on port 1234?")
            print("      ✓ Does the URL match: " + self.base_url)
            return 1
        print(f"    ✅ Models: {models}")

        # 2. /v1/chat/completions
        print()
        print("[2] POST /v1/chat/completions ...")
        reply = self.chat("You are a helpful assistant.", "Reply with the single word: OK")
        if not reply:
            print(f"    ❌ {self._last_error}")
            return 1
        print(f"    ✅ Reply: {reply!r}")

        print()
        print("=" * 70)
        print("✅ LM STUDIO IS READY")
        print("=" * 70)
        return 0
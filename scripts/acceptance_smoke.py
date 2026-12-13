"""Read-only HTTP/OpenAPI/WebSocket acceptance smoke test for a running server.

It never starts, stops, or resets a replay and never submits a research job.
Use the browser-smoke server on loopback, for example port 8001.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

try:
    import websockets
except ImportError:  # pragma: no cover - actionable error for a user setup
    websockets = None


def request_json(base_url: str, path: str) -> tuple[int, object, str]:
    req = Request(base_url.rstrip("/") + path, headers={"Accept": "application/json"})
    try:
        with urlopen(req, timeout=5) as response:
            raw = response.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
            return response.status, parsed, raw
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, None, raw


def request_text(base_url: str, path: str) -> tuple[int, str]:
    req = Request(base_url.rstrip("/") + path, headers={"Accept": "text/html,*/*"})
    try:
        with urlopen(req, timeout=5) as response:
            return response.status, response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


async def check_websocket(base_url: str) -> dict:
    if websockets is None:
        raise RuntimeError("The 'websockets' package is required; install requirements.txt")
    parsed = urlparse(base_url)
    ws_scheme = "wss" if parsed.scheme == "https" else "ws"
    ws_url = f"{ws_scheme}://{parsed.netloc}/ws"
    async with websockets.connect(ws_url, open_timeout=4, close_timeout=2, max_size=2_000_000) as ws:
        raw = await asyncio.wait_for(ws.recv(), timeout=4)
        payload = json.loads(raw)
        if payload.get("type") != "replay_status":
            raise AssertionError(f"Unexpected initial WebSocket message: {payload!r}")
        return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        parser.error("--base-url must be an absolute http(s) URL")

    passed = 0
    failed = 0

    def ok(label: str, detail: str = "") -> None:
        nonlocal passed
        passed += 1
        print(f"PASS  {label}" + (f" — {detail}" if detail else ""))

    def fail(label: str, detail: str) -> None:
        nonlocal failed
        failed += 1
        print(f"FAIL  {label} — {detail}")

    print(f"Temporal SNA read-only acceptance smoke: {base_url}")
    for path, marker in [
        ("/", "Temporal SNA"),
        ("/dashboard", ""),
        ("/monitor", ""),
        ("/research", "Research Jobs"),
    ]:
        try:
            status, body = request_text(base_url, path)
            if status == 200 and (not marker or marker in body):
                ok(f"GET {path}", f"HTTP {status}")
            else:
                fail(f"GET {path}", f"HTTP {status}; expected HTTP 200 and marker {marker!r}")
        except (URLError, TimeoutError, OSError) as exc:
            fail(f"GET {path}", f"{type(exc).__name__}: {exc}")

    for path, expected_type in [
        ("/api/health", dict),
        ("/api/config/thresholds", dict),
        ("/api/runs", list),
        ("/api/replay/status", dict),
        ("/api/research/jobs", list),
    ]:
        try:
            status, payload, raw = request_json(base_url, path)
            if status == 200 and isinstance(payload, expected_type):
                if path == "/api/health" and payload.get("status") != "ok":
                    fail(f"GET {path}", f"unexpected health payload: {payload!r}")
                else:
                    detail = f"HTTP {status}"
                    if path == "/api/replay/status":
                        detail += f"; state={payload.get('state')}"
                    ok(f"GET {path}", detail)
            else:
                fail(f"GET {path}", f"HTTP {status}; response type={type(payload).__name__}; body={raw[:250]!r}")
        except (URLError, TimeoutError, OSError) as exc:
            fail(f"GET {path}", f"{type(exc).__name__}: {exc}")

    try:
        status, schema, raw = request_json(base_url, "/openapi.json")
        expected = {
            "/api/research/jobs": {"get", "post"},
            "/api/research/jobs/{job_id}": {"get"},
            "/api/research/jobs/{job_id}/logs": {"get"},
            "/api/research/jobs/{job_id}/cancel": {"post"},
            "/api/research/jobs/{job_id}/artifacts": {"get"},
            "/api/research/jobs/{job_id}/report": {"get"},
        }
        paths = schema.get("paths", {}) if isinstance(schema, dict) else {}
        missing = {
            path: sorted(methods - set(paths.get(path, {}).keys()))
            for path, methods in expected.items()
            if not methods <= set(paths.get(path, {}).keys())
        }
        if status == 200 and not missing:
            ok("GET /openapi.json", "all six research-job API paths and required methods present")
        else:
            fail("GET /openapi.json", f"HTTP {status}; missing routes/methods={missing}; body={raw[:250]!r}")
    except (URLError, TimeoutError, OSError) as exc:
        fail("GET /openapi.json", f"{type(exc).__name__}: {exc}")

    try:
        payload = asyncio.run(check_websocket(base_url))
        ok("WebSocket /ws", f"initial state={payload.get('state')}, type={payload.get('type')}")
    except Exception as exc:
        fail("WebSocket /ws", f"{type(exc).__name__}: {exc}")

    print(f"\nRESULT: {passed} passed, {failed} failed")
    print("This check is read-only; it does not verify browser-console errors or click replay controls.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

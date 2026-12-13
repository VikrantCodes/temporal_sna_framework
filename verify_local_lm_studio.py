#!/usr/bin/env python3
"""Check that the required model is served by LM Studio on localhost only.

The script rejects every non-loopback host before making a request. It uses a
read-only GET to /v1/models and sends no prompts or dataset content.
"""
from __future__ import annotations

import argparse
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:1234")
    parser.add_argument("--model", default="qwen/qwen3-4b-2507")
    parser.add_argument("--timeout", type=float, default=3.0)
    args = parser.parse_args()

    parsed = urlparse(args.base_url)
    if parsed.scheme != "http" or parsed.hostname not in LOCAL_HOSTS:
        raise SystemExit("REFUSED: base URL must be http://127.0.0.1, localhost, or [::1]; no remote calls allowed")
    url = args.base_url.rstrip("/") + "/v1/models"
    request = Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urlopen(request, timeout=max(0.1, args.timeout)) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, HTTPError, TimeoutError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "unavailable", "url": url, "error": str(exc), "remote_fallback": False}, indent=2))
        return 2

    items = payload.get("data", []) if isinstance(payload, dict) else []
    available = [str(item.get("id", "")) for item in items if isinstance(item, dict)]
    matched = args.model in available or any(x.endswith("/" + args.model.split("/")[-1]) for x in available)
    report = {
        "status": "ready" if matched else "service_ready_model_not_found",
        "url": url,
        "requested_model": args.model,
        "available_models": available,
        "model_match": matched,
        "remote_fallback": False,
        "request_type": "read_only_models_endpoint; no prompt/data sent",
    }
    print(json.dumps(report, indent=2))
    return 0 if matched else 3


if __name__ == "__main__":
    raise SystemExit(main())

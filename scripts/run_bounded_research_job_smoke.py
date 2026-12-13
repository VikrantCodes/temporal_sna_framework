"""Opt-in real CLI job check through the running Research Jobs API.

This creates a separate .patch_staging overlay, submits at most 20 windows with
benchmark and agentic phases off, and polls status/log/artifacts/report endpoints.
It does invoke the real research CLI and may use CPU; run only after review.
"""
from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_research_job_smoke_overlay import write_overlay


def api(base_url: str, path: str, *, method: str = "GET", body: dict | None = None, timeout: float = 8.0) -> tuple[int, object, str]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = Request(
        base_url.rstrip("/") + path,
        data=data,
        method=method,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                value = None
            return response.status, value, raw
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = None
        return exc.code, value, raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--max-windows", type=int, default=20, choices=range(10, 31))
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument("--confirm-real-job", action="store_true", help="Required: this submits a real bounded research CLI job")
    args = parser.parse_args()
    if not args.confirm_real_job:
        parser.error("Refusing to launch a real research job without --confirm-real-job")
    if args.timeout_seconds < 30 or args.timeout_seconds > 3600:
        parser.error("timeout-seconds must be in the range 30..3600")

    root = args.project_root.resolve()
    base_config = root / "app/config/research.yaml"
    if not base_config.is_file():
        parser.error(f"Research config not found: {base_config}")

    status, health, raw = api(args.base_url, "/api/health")
    if status != 200 or not isinstance(health, dict) or health.get("status") != "ok":
        parser.error(f"Server health check failed: HTTP {status}: {raw[:300]}")
    status, page, raw = api(args.base_url, "/api/research/jobs")
    if status != 200 or not isinstance(page, list):
        parser.error(f"Research Jobs API is unavailable: HTTP {status}: {raw[:300]}")

    overlay = write_overlay(root)
    body = {
        "config": "app/config/research.yaml",
        "overlays": [overlay.relative_to(root).as_posix()],
        "benchmark": "off",
        "agentic": "off",
        "max_windows": args.max_windows,
        "seeds": None,
        "log_level": "INFO",
    }
    status, job, raw = api(args.base_url, "/api/research/jobs", method="POST", body=body)
    if status != 202 or not isinstance(job, dict) or not job.get("job_id"):
        print(f"SUBMISSION FAILED: HTTP {status}: {raw[:1000]}")
        return 1

    job_id = str(job["job_id"])
    print("REAL RESEARCH JOB SUBMITTED")
    print(f"Job ID: {job_id}")
    print(f"Overlay: {overlay.relative_to(root)}")
    print(f"Max windows: {args.max_windows}; benchmark=off; agentic=off; model=small Isolation Forest")
    print("This run checks integration only; it is not detector-quality or scientific evidence.")

    deadline = time.monotonic() + args.timeout_seconds
    last_status = None
    while time.monotonic() < deadline:
        status, current, raw = api(args.base_url, f"/api/research/jobs/{job_id}")
        if status != 200 or not isinstance(current, dict):
            print(f"STATUS QUERY FAILED: HTTP {status}: {raw[:1000]}")
            return 1
        last_status = current.get("status")
        print(f"Status: {last_status}; pid={current.get('pid')}; exit_code={current.get('exit_code')}")
        if last_status in {"COMPLETED", "FAILED", "CANCELLED"}:
            break
        time.sleep(2)
    else:
        print("TIMEOUT: job remains active. Do not launch another job; inspect it in /research and cancel if appropriate.")
        return 2

    status, logs, raw = api(args.base_url, f"/api/research/jobs/{job_id}/logs")
    if status == 200 and isinstance(logs, dict):
        print("\n--- Worker log tail ---")
        print(str(logs.get("log", ""))[-8000:])
    status, artifacts, raw = api(args.base_url, f"/api/research/jobs/{job_id}/artifacts")
    if status == 200 and isinstance(artifacts, dict):
        print(f"Artifacts listed: {len(artifacts.get('artifacts', []))}")
    status, report, raw = api(args.base_url, f"/api/research/jobs/{job_id}/report")
    if status == 200 and isinstance(report, dict):
        print(f"Report artifact present: {bool(report.get('markdown_report') or report.get('json_report'))}")

    if last_status == "COMPLETED":
        print(f"REAL RESEARCH JOB SMOKE: PASS (job_id={job_id})")
        return 0
    print(f"REAL RESEARCH JOB SMOKE: NOT PASS (terminal status={last_status}, job_id={job_id})")
    print("Preserve the job logs/report and diagnose the reported reason; don't reinterpret this as a detector-quality failure.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

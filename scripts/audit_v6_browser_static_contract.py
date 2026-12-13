#!/usr/bin/env python3
"""Audit source-level browser/API contracts without pretending to run a browser.

Checks replay-route declarations, corresponding controls/handlers in both HTML
views, and research-job endpoint declarations where they are defined. It does not
exercise JavaScript or claim manual browser acceptance.
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

CORE_ROUTES = {
    "/": ("GET",),
    "/dashboard": ("GET",),
    "/monitor": ("GET",),
    "/api/health": ("GET",),
    "/api/replay/start": ("POST",),
    "/api/replay/pause": ("POST",),
    "/api/replay/resume": ("POST",),
    "/api/replay/stop": ("POST",),
    "/api/replay/reset": ("POST",),
    "/api/replay/status": ("GET",),
    "/api/replay/speed": ("POST",),
}
RESEARCH_ROUTE_TOKENS = (
    "/api/research/jobs", "/api/research/jobs/{job_id}",
    "/api/research/jobs/{job_id}/logs", "/api/research/jobs/{job_id}/cancel",
    "/api/research/jobs/{job_id}/artifacts", "/api/research/jobs/{job_id}/report",
)
CONTROLS = ("start", "pause", "resume", "stop", "reset")


def audit(project_root: Path) -> dict:
    api_dir = project_root / "app/api"
    server = api_dir / "server.py"
    result = {
        "schema_version": "v6_browser_static_contract_v1",
        "status": "blocked",
        "project_root": str(project_root),
        "checks": {},
        "source_level_only": True,
        "manual_browser_acceptance_performed": False,
        "limitations": [
            "Static route/HTML source checks do not prove the application server starts.",
            "They do not verify JavaScript console errors, actual WebSocket log separation, visual layout, or a human Start/Pause/Resume/Stop/Reset sequence.",
        ],
    }
    if not server.is_file():
        result["error"] = "app/api/server.py missing"
        return result
    server_text = server.read_text(encoding="utf-8", errors="replace")
    route_results = {}
    for route, methods in CORE_ROUTES.items():
        source_methods = []
        for method in methods:
            pattern = rf"@app\.{method.lower()}\(\s*['\"]{re.escape(route)}['\"]"
            if re.search(pattern, server_text):
                source_methods.append(method)
        route_results[route] = {"required_methods": list(methods), "found_methods": source_methods, "ok": len(source_methods) == len(methods)}
    result["checks"]["core_routes"] = {"status": "pass" if all(v["ok"] for v in route_results.values()) else "fail", "routes": route_results}

    page_results = {}
    handler_paths = ("/api/replay/start", "/api/replay/pause", "/api/replay/resume", "/api/replay/stop", "/api/replay/reset", "/api/replay/speed")
    for page_name in ("dashboard.html", "monitor.html"):
        page = api_dir / page_name
        if not page.is_file():
            page_results[page_name] = {"status": "fail", "error": "page missing"}
            continue
        content = page.read_text(encoding="utf-8", errors="replace")
        missing_controls = [name for name in CONTROLS if f'id="btn-{name}"' not in content]
        missing_handlers = [route for route in handler_paths if route not in content]
        page_results[page_name] = {
            "status": "pass" if not missing_controls and not missing_handlers else "fail",
            "missing_control_ids": missing_controls,
            "missing_replay_handler_paths": missing_handlers,
        }
    result["checks"]["dashboard_controls_and_handlers"] = {
        "status": "pass" if all(v.get("status") == "pass" for v in page_results.values()) and len(page_results) == 2 else "fail",
        "pages": page_results,
    }

    py_sources = [p for p in api_dir.rglob("*.py") if p.is_file()]
    combined = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in py_sources)
    research_results = {}
    for token in RESEARCH_ROUTE_TOKENS:
        # Path parameters vary (id, job_id, task_id); normalize token recognition.
        if "{job_id}" in token:
            route_base = token.replace("{job_id}", r"\{(?:job_id|id|task_id)\}")
            found = bool(re.search(route_base, combined))
        else:
            found = token in combined
        research_results[token] = found
    research_ok = bool(py_sources) and all(research_results.values())
    result["checks"]["research_job_route_source_contract"] = {
        "status": "pass" if research_ok else "review_required",
        "routes": research_results,
        "source_files_scanned": [str(p.relative_to(project_root)) for p in py_sources],
        "note": "Route signatures can be composed through FastAPI routers; inspect the mounted router when a literal route token is absent.",
    }
    core_ok = result["checks"]["core_routes"]["status"] == "pass" and result["checks"]["dashboard_controls_and_handlers"]["status"] == "pass"
    result["status"] = "pass_source_contract_only" if core_ok else "fail_source_contract"
    result["manual_browser_acceptance_performed"] = False
    result["scientific_or_runtime_claim"] = "No live server, browser interaction, JavaScript console, or websocket test was performed by this static audit."
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output", default="research_runs/v6_browser_static_contract.json")
    args = parser.parse_args()
    root = Path(args.project_root).expanduser().resolve()
    output = Path(args.output).expanduser()
    if not output.is_absolute(): output = root / output
    report = audit(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(output), "manual_browser_acceptance_performed": False}, indent=2))
    return 0 if report["status"] == "pass_source_contract_only" else 2

if __name__ == "__main__":
    raise SystemExit(main())

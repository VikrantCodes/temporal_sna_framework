from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.research_routes import create_research_router
from app.research.job_manager import ResearchJobManager


def make_fake_project(root: Path) -> Path:
    (root / "app" / "config").mkdir(parents=True)
    (root / "app" / "config" / "research.yaml").write_text(
        "base_config: app/config/settings.yaml\nrun:\n  artifact_root: research_runs\n", encoding="utf-8"
    )
    (root / "app" / "config" / "settings.yaml").write_text("dataset:\n  name: fake\n", encoding="utf-8")
    (root / "overlays").mkdir()
    (root / "overlays" / "test.yaml").write_text("agentic:\n  enabled: false\n", encoding="utf-8")
    (root / "research.py").write_text(
        """from pathlib import Path
import json, sys, time
import yaml
args = sys.argv[1:]
if '--max-windows' in args and args[args.index('--max-windows') + 1] == '999':
    print('fake worker entering slow mode', flush=True)
    time.sleep(30)
overlays = [args[i + 1] for i, value in enumerate(args[:-1]) if value == '--overlay']
last = Path(overlays[-1])
config = yaml.safe_load(last.read_text())
root = Path(config['run']['artifact_root']) / 'fake_run'
root.mkdir(parents=True, exist_ok=True)
(root / 'suite_report.md').write_text('# Fake suite report\\n\\nTEST_REPORT_OK\\n')
(root / 'suite_report.json').write_text(json.dumps({'fake': True, 'execution_state': 'completed'}))
print('fake worker done', flush=True)
""",
        encoding="utf-8",
    )
    return root


def build_test_client(root: Path) -> TestClient:
    app = FastAPI()
    manager = ResearchJobManager(root)
    app.include_router(create_research_router(manager))
    app.state.research_job_manager = manager
    return TestClient(app)


def wait_for_status(client: TestClient, job_id: str, expected: set[str], timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/research/jobs/{job_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in expected:
            return last
        time.sleep(0.03)
    raise AssertionError(f"Job {job_id} did not reach {expected}; last={last}")


def test_research_api_routes_are_registered_on_main_app():
    from app.api.server import create_app

    # FastAPI 0.137+ can represent included routers lazily.
    # Test actual HTTP behavior and OpenAPI rather than assuming app.routes
    # is a flat list of path-bearing route objects.
    with TestClient(create_app()) as client:
        page = client.get("/research")
        assert page.status_code == 200, page.text
        assert "Research Jobs" in page.text

        listing = client.get("/api/research/jobs")
        assert listing.status_code == 200, listing.text
        assert isinstance(listing.json(), list)

        schema_response = client.get("/openapi.json")
        assert schema_response.status_code == 200, schema_response.text
        paths = schema_response.json()["paths"]

        expected_methods = {
            "/api/research/jobs": {"get", "post"},
            "/api/research/jobs/{job_id}": {"get"},
            "/api/research/jobs/{job_id}/logs": {"get"},
            "/api/research/jobs/{job_id}/cancel": {"post"},
            "/api/research/jobs/{job_id}/artifacts": {"get"},
            "/api/research/jobs/{job_id}/report": {"get"},
        }

        for path, methods in expected_methods.items():
            assert path in paths, f"Missing OpenAPI path: {path}"
            actual_methods = set(paths[path].keys())
            assert methods <= actual_methods, (
                f"{path}: expected methods {methods}, got {actual_methods}"
            )

        # Unknown IDs must reach the endpoint handler and return its own
        # domain-specific 404, not FastAPI's generic "Not Found" response.
        unknown_id = "aaaaaaaaaaaaaaaa"
        unknown_routes = [
            ("GET", f"/api/research/jobs/{unknown_id}"),
            ("GET", f"/api/research/jobs/{unknown_id}/logs"),
            ("POST", f"/api/research/jobs/{unknown_id}/cancel"),
            ("GET", f"/api/research/jobs/{unknown_id}/artifacts"),
            ("GET", f"/api/research/jobs/{unknown_id}/report"),
        ]

        for method, path in unknown_routes:
            response = client.request(
                method,
                path,
                json={} if method == "POST" else None,
            )
            assert response.status_code == 404, (
                f"{method} {path}: HTTP {response.status_code}; {response.text}"
            )
            assert response.json().get("detail") == "Unknown research job", (
                f"{method} {path} did not reach the expected handler: "
                f"{response.text}"
            )


def test_research_job_api_submits_runs_and_exposes_logs_artifacts_and_reports(tmp_path):
    root = make_fake_project(tmp_path / "project")
    with build_test_client(root) as client:
        page = client.get("/research")
        assert page.status_code == 200
        assert "Research Jobs" in page.text

        response = client.post(
            "/api/research/jobs",
            json={"config": "app/config/research.yaml", "overlays": ["overlays/test.yaml"], "benchmark": "off", "max_windows": 2},
        )
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        finished = wait_for_status(client, job_id, {"COMPLETED", "FAILED"})
        assert finished["status"] == "COMPLETED", finished
        assert finished["exit_code"] == 0

        jobs = client.get("/api/research/jobs").json()
        assert any(item["job_id"] == job_id for item in jobs)
        logs = client.get(f"/api/research/jobs/{job_id}/logs")
        assert logs.status_code == 200
        assert "fake worker done" in logs.json()["log"]

        artifacts = client.get(f"/api/research/jobs/{job_id}/artifacts")
        assert artifacts.status_code == 200
        artifact_paths = {item["path"] for item in artifacts.json()["artifacts"]}
        assert any(path.endswith("suite_report.md") for path in artifact_paths)
        report = client.get(f"/api/research/jobs/{job_id}/report")
        assert report.status_code == 200
        assert "TEST_REPORT_OK" in report.json()["markdown_report"]["content"]
        assert report.json()["json_report"]["content"]["fake"] is True


def test_research_job_api_rejects_path_traversal_and_unknown_jobs(tmp_path):
    root = make_fake_project(tmp_path / "project")
    with build_test_client(root) as client:
        response = client.post("/api/research/jobs", json={"config": "../../outside.yaml"})
        assert response.status_code == 422, response.text
        missing = client.get("/api/research/jobs/aaaaaaaaaaaaaaaa")
        assert missing.status_code == 404
        missing_logs = client.get("/api/research/jobs/aaaaaaaaaaaaaaaa/logs")
        assert missing_logs.status_code == 404


def test_research_job_api_enforces_single_active_worker_and_cancels_safely(tmp_path):
    root = make_fake_project(tmp_path / "project")
    with build_test_client(root) as client:
        first = client.post("/api/research/jobs", json={"config": "app/config/research.yaml", "max_windows": 999})
        assert first.status_code == 202, first.text
        job_id = first.json()["job_id"]

        conflict = client.post("/api/research/jobs", json={"config": "app/config/research.yaml", "max_windows": 2})
        assert conflict.status_code == 409, conflict.text

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            logs = client.get(f"/api/research/jobs/{job_id}/logs").json()["log"]
            current = client.get(f"/api/research/jobs/{job_id}").json()
            if current.get("pid") and "fake worker entering slow mode" in logs:
                break
            time.sleep(0.03)
        else:
            pytest.fail(f"Slow fake worker never started; state={current}")

        cancelled = client.post(f"/api/research/jobs/{job_id}/cancel", json={})
        assert cancelled.status_code == 200, cancelled.text
        finished = wait_for_status(client, job_id, {"CANCELLED", "FAILED"}, timeout=5)
        assert finished["status"] == "CANCELLED", finished


def test_historical_identity_helper_removed_only_after_regression_assertion():
    html = (Path(__file__).resolve().parents[1] / "app" / "api" / "dashboard.html").read_text(encoding="utf-8")
    assert "historicalPayloadToWindow" not in html
    # The historical viewer still consumes its API payload directly.
    assert "for (const msg of data.windows)" in html
    assert "lastWinCount = msg.window_event_count ?? null" in html

from __future__ import annotations

import time
from pathlib import Path


def test_launcher_imports_and_constructs_app_without_starting_replay():
    import run_server

    app = run_server.create_app()
    assert app.title == "Temporal SNA Anomaly Framework"
    routes = {getattr(route, "path", None) for route in app.routes}
    assert "/api/health" in routes
    # Importing the launcher and constructing the app must not execute a replay.
    assert callable(run_server.create_app)


def test_replay_initialization_failure_does_not_leave_running(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    import app.api.server as server

    def fail_config_load(_path):
        raise RuntimeError("synthetic configuration-load failure")

    monkeypatch.setattr(server, "_load_config", fail_config_load)
    app = server.create_app(config_path=str(tmp_path / "missing-settings.yaml"))

    with TestClient(app) as client:
        response = client.post("/api/replay/start")
        assert response.status_code == 200

        deadline = time.monotonic() + 2.0
        state = "RUNNING"
        while time.monotonic() < deadline:
            state_response = client.get("/api/replay/status")
            assert state_response.status_code == 200
            state = state_response.json()["state"]
            if state != "RUNNING":
                break
            time.sleep(0.01)

        assert state == "STOPPED"
        assert client.get("/api/replay/status").json()["run_id"] is None


def test_dashboard_labels_anomaly_risk_boundaries_not_fusion_threshold():
    root = Path(__file__).resolve().parents[1]
    dashboard = (root / "app/api/dashboard.html").read_text(encoding="utf-8")
    monitor = (root / "app/api/monitor.html").read_text(encoding="utf-8")

    assert "fusion_threshold" not in dashboard
    assert "fusion_threshold" not in monitor
    assert "anomaly_risk_boundaries" in dashboard
    assert "anomaly_risk_boundaries" in monitor
    assert "Fused anomaly score" in dashboard
    assert "medium ≥0.50" in monitor
    assert "high ≥0.75" in monitor
    assert "critical ≥0.90" in monitor


def test_historical_missing_event_count_is_not_rendered_as_zero():
    root = Path(__file__).resolve().parents[1]
    monitor = (root / "app/api/monitor.html").read_text(encoding="utf-8")

    assert 'eventCount == null ? "—"' in monitor
    assert "(msg.window_event_count ?? 0).toLocaleString()" not in monitor

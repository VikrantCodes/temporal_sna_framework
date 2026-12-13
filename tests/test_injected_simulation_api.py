from __future__ import annotations

from fastapi.testclient import TestClient


def test_injected_simulation_page_and_api_are_registered():
    from app.api.server import create_app

    with TestClient(create_app()) as client:
        page = client.get("/injected-simulation")
        assert page.status_code == 200
        assert "Injected Timeline Simulation" in page.text
        assert "ground-truth" in page.text.lower()
        schema = client.get("/openapi.json").json()["paths"]
        assert "/api/simulation/injected/start" in schema
        assert "/api/simulation/injected/{simulation_id}" in schema
        assert "/api/simulation/injected/{simulation_id}/report" in schema


def test_injected_simulation_rejects_too_small_window_budget_without_launching():
    from app.api.server import create_app

    with TestClient(create_app()) as client:
        response = client.post(
            "/api/simulation/injected/start",
            json={"max_events": 10000, "max_windows": 32, "seed": 3, "severity": "low"},
        )
        assert response.status_code == 422
        status = client.get("/api/replay/status").json()
        assert status["state"] == "IDLE"


def test_injected_simulation_rejects_unknown_family_and_unknown_id():
    from app.api.server import create_app

    with TestClient(create_app()) as client:
        response = client.post(
            "/api/simulation/injected/start",
            json={"max_events": 10000, "max_windows": 100, "families": ["MADE_UP_FAMILY"]},
        )
        assert response.status_code == 422
        missing = client.get("/api/simulation/injected/not-a-simulation")
        assert missing.status_code == 404


def test_injected_simulation_route_does_not_replace_baseline_replay_routes():
    from app.api.server import create_app

    with TestClient(create_app()) as client:
        schema = client.get("/openapi.json").json()["paths"]
        for path in (
            "/api/replay/start", "/api/replay/pause", "/api/replay/resume",
            "/api/replay/stop", "/api/replay/reset", "/api/replay/status",
        ):
            assert path in schema

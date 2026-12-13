from __future__ import annotations

from pathlib import Path

import pytest

from scripts.prepare_browser_smoke_config import build_smoke_config, prepare_smoke_config
from scripts.prepare_research_job_smoke_overlay import build_overlay, write_overlay


def test_browser_smoke_config_is_bounded_and_isolated(tmp_path):
    base = {
        "dataset": {"mode": "full", "sample": {"max_events": 50000, "prefetch_multiplier": 20}},
        "stream": {"max_windows": None, "replay_speed": "real_time"},
        "storage": {"path": "data/db/sna_framework.db"},
        "logging": {"file": "logs/module9.log"},
        "agent": {"require_llm": True, "diagnostic_skip_llm": False, "lm_studio": {"enabled": True}},
    }
    built = build_smoke_config(base, project_root=tmp_path, max_events=750, max_windows=3)
    assert built["dataset"]["mode"] == "sample"
    assert built["dataset"]["sample"]["max_events"] == 750
    assert built["dataset"]["sample"]["prefetch_multiplier"] <= 5
    assert built["stream"]["max_windows"] == 3
    assert built["stream"]["replay_speed"] == "fast"
    assert built["storage"]["path"] == ".patch_staging/browser_smoke.sqlite"
    assert built["logging"]["file"] == ".patch_staging/browser_smoke.log"
    assert built["agent"]["require_llm"] is False
    assert built["agent"]["diagnostic_skip_llm"] is True
    assert built["agent"]["lm_studio"]["enabled"] is False
    # Builder must not mutate the caller's production config.
    assert base["dataset"]["mode"] == "full"
    assert base["storage"]["path"] == "data/db/sna_framework.db"


def test_browser_smoke_config_rejects_unbounded_or_invalid_limits(tmp_path):
    base = {"dataset": {}, "stream": {}, "storage": {}, "logging": {}, "agent": {}}
    for event_count in (0, -1, 10001, True):
        with pytest.raises(ValueError):
            build_smoke_config(base, project_root=tmp_path, max_events=event_count, max_windows=4)
    for window_count in (0, -1, 21, True):
        with pytest.raises(ValueError):
            build_smoke_config(base, project_root=tmp_path, max_events=1000, max_windows=window_count)


def test_browser_smoke_config_writes_only_inside_patch_staging(tmp_path):
    root = tmp_path / "project"
    (root / "app" / "config").mkdir(parents=True)
    (root / "app" / "config" / "settings.yaml").write_text(
        "dataset:\n  mode: full\nstream: {}\nstorage: {}\nlogging: {}\nagent: {}\n",
        encoding="utf-8",
    )
    out = prepare_smoke_config(root, reset_db=False)
    assert out == (root / ".patch_staging/browser_smoke_settings.yaml").resolve()
    assert out.is_file()
    with pytest.raises(ValueError):
        prepare_smoke_config(root, output=root / "app/config/overwrite.yaml")


def test_research_job_smoke_overlay_disables_scientific_phases_and_keeps_one_light_model():
    overlay = build_overlay()
    assert overlay["dataset"]["mode"] == "sample"
    assert overlay["dataset"]["sample"]["max_events"] == 1000
    assert overlay["run"]["max_windows"] == 20
    assert overlay["benchmark"]["enabled"] is False
    assert overlay["agentic"]["enabled"] is False
    assert overlay["risk_learning"]["enabled"] is False
    assert overlay["mitigation_comparison"]["enabled"] is False
    enabled = [name for name, config in overlay["models"].items() if config.get("enabled")]
    assert enabled == ["ml.isolation_forest"]
    assert overlay["models"]["ml.isolation_forest"]["n_estimators"] == 16


def test_research_job_overlay_write_is_confined_to_patch_staging(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    path = write_overlay(root)
    assert path == (root / ".patch_staging/research_job_smoke_overlay.yaml").resolve()
    assert path.is_file()
    with pytest.raises(ValueError):
        write_overlay(root, root / "app/config/research_smoke.yaml")

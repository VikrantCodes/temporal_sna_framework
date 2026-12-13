from __future__ import annotations

from pathlib import Path
import yaml

from app.models.registry import list_models
from app.research.orchestrator import (
    ResearchOrchestrator,
    controller_training_threshold,
    include_in_collective_evidence,
)


def test_expansion_overlay_covers_and_enables_all_registered_model_families():
    root = Path(__file__).resolve().parents[2]
    overlay_path = root / "research_model_expansion_overlay.yaml"
    overlay = yaml.safe_load(overlay_path.read_text(encoding="utf-8"))
    configured = overlay["models"]
    registry_names = {item["name"] for item in list_models()}
    assert registry_names <= set(configured), sorted(registry_names - set(configured))
    assert all(configured[name].get("enabled") is True for name in registry_names)
    assert {configured[n]["family"] for n in registry_names} >= {"ml", "dl", "gnn"}
    assert overlay["model_comparison"]["fit_policy"] == "chronological_train_only"
    assert "traditional.fusion" in overlay["model_comparison"]["derived_signal_exclusions"]


def test_integrity_guards_remain_enabled_for_model_expansion():
    # These are execution safeguards, not metrics tuned on the same validation split.
    assert include_in_collective_evidence("traditional.fusion") is False
    assert include_in_collective_evidence("traditional.zscore") is True
    values = [0.0, 1.0, 2.0, 3.0]
    assert controller_training_threshold(values, 0.75) == 2.25


def test_expansion_overlay_resolves_without_enabling_blocked_data_phases():
    root = Path(__file__).resolve().parents[2]
    config = ResearchOrchestrator.load_config(
        root / "app/config/research.yaml",
        overlays=[root / "research_model_expansion_overlay.yaml"],
    )
    assert set(config["models"]) == {item["name"] for item in list_models()}
    assert config["collective_controller"]["decision_sensitivity"]["enabled"] is True
    assert config.get("agentic", {}).get("enabled", False) is False
    assert config.get("risk_learning", {}).get("enabled", False) is False
    assert config.get("generalization", {}).get("enabled", False) is False
    assert config["benchmark"]["protocol"]["randomize_target_windows"] is True

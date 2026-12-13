from scripts.audit_advanced_research_coverage import build_coverage_report


def test_coverage_audit_separates_implemented_methods_from_scientific_gates():
    report = build_coverage_report()
    assert report["status"] == "SOURCE_COVERAGE_AUDIT_ONLY"
    assert report["added_models_missing"] == []
    assert "gnn.gcn_autoencoder" in report["family_summary"]["gnn"]["models"]
    assert report["scientific_evidence_gates"]["native_public_dataset_anomaly_labels"] == "BLOCKED_NOT_PROVIDED_BY_COLLEGEMSG"
    assert report["scientific_evidence_gates"]["model_registration_is_not_validation"] is True


def test_public_runner_wires_advanced_models_twin_and_offline_mitigation():
    from pathlib import Path
    from app.models.registry import list_models
    from app.research.orchestrator import ResearchOrchestrator
    from scripts.run_public_dataset_realtime_simulation import _default_model_overlays

    root = Path(__file__).resolve().parents[2]
    overlay_paths = _default_model_overlays() + [root / "research_public_dataset_realtime_overlay.yaml"]
    assert any(path.name == "research_advanced_models_overlay.yaml" for path in overlay_paths)
    config = ResearchOrchestrator.load_config(root / "app/config/research.yaml", overlays=overlay_paths)
    registry_names = {item["name"] for item in list_models()}
    assert set(config["models"]) == registry_names
    assert all(config["models"][name].get("enabled") is True for name in registry_names)
    assert config["ai_twin"]["enabled"] is True
    assert config["mitigation_research"]["enabled"] is True
    assert config["risk_learning"]["independent_labels"] is False

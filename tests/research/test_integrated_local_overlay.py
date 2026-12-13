from __future__ import annotations

from pathlib import Path

from app.research.orchestrator import ResearchOrchestrator


def test_integrated_overlay_reenables_modules_after_detector_only_v3_overlay():
    root = Path(__file__).resolve().parents[2]
    config = ResearchOrchestrator.load_config(
        root / 'app/config/research.yaml',
        [
            root / 'collective_state_sensitivity_overlay.yaml',
            root / 'multi_model_research_overlay.yaml',
            root / 'research_completion_overlay.yaml',
            root / 'recovery_isolated_episode_overlay.yaml',
            root / 'research_integrated_local_overlay.yaml',
        ],
    )
    for key in (
        'ai_twin', 'mitigation_research', 'risk_learning', 'agentic',
        'mitigation_comparison', 'generalization', 'representation_parity',
        'collective_controller',
    ):
        assert config[key]['enabled'] is True, key
    assert config['agentic']['local_only'] is True
    assert config['agentic']['lm_studio']['base_url'] == 'http://127.0.0.1:1234'
    assert config['agentic']['lm_studio']['model'] == 'qwen/qwen3-4b-2507'
    assert config['collective_controller']['reasoner']['enabled'] is True
    assert config['collective_controller']['decision_sensitivity']['enabled'] is False
    assert all(bool(m.get('enabled', True)) for m in config['models'].values())

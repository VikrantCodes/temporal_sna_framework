from copy import deepcopy
import pytest

from app.research.protocol_guard import validate_research_config


@pytest.fixture
def valid_cfg():
    return {
        "benchmark": {"enabled": True, "protocol": {"anomaly_families": ["A", "B"]}},
        "collective_controller": {
            "enabled": True,
            "sample_partition": "validation",
            "sample_size": 0,
            "counterfactual_verification": True,
            "reasoner": {"enabled": False},
            "decision_sensitivity": {
                "enabled": True,
                "require_validation_protocol": True,
                "counterfactual_action": {"action": "EDGE_DOWNWEIGHTING", "parameters": {"factor": 0.5}},
            },
        },
    }


def test_valid_sensitivity_config_passes(valid_cfg):
    result = validate_research_config(valid_cfg, benchmark_mode="on")
    assert result["status"] == "passed"
    assert result["sample_partition"] == "validation"


@pytest.mark.parametrize("path,value,match", [
    (("collective_controller", "sample_partition"), "test", "validation"),
    (("collective_controller", "sample_size"), 24, "sample_size: 0"),
    (("collective_controller", "counterfactual_verification"), False, "counterfactual_verification"),
])
def test_invalid_sensitivity_config_fails_closed(valid_cfg, path, value, match):
    cfg = deepcopy(valid_cfg)
    node = cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        validate_research_config(cfg, benchmark_mode="on")


def test_smoke_limit_and_benchmark_off_are_rejected(valid_cfg):
    with pytest.raises(ValueError, match="max-windows"):
        validate_research_config(valid_cfg, benchmark_mode="on", max_windows=20)
    with pytest.raises(ValueError, match="benchmark off"):
        validate_research_config(valid_cfg, benchmark_mode="off")


def test_frozen_policy_heldout_config_passes_without_grid_search():
    cfg = {
        "benchmark": {"enabled": True},
        "collective_controller": {
            "enabled": True,
            "sample_partition": "test",
            "sample_size": 0,
            "counterfactual_verification": True,
            "reasoner": {"enabled": False},
            "decision_policy": {
                "min_available_detectors": 2,
                "min_comparable_scores": 2,
                "action_score_threshold": 0.7,
                "no_action_score_threshold": 0.3,
                "min_decision_agreement": 0.67,
                "min_risk_score": 0.35,
                "risk_gate_mode": "level_and_score",
                "risk_gate_order": "score_first",
                "actionable_risk_levels": ["medium", "high", "critical"],
            },
            "fixed_policy_counterfactual_evaluation": {
                "enabled": True,
                "policy_id": "policy_from_development",
                "selected_from_development_summary": "research_runs/decision_sensitivity_development/aggregate.csv",
                "counterfactual_action": {"action": "EDGE_DOWNWEIGHTING", "parameters": {"factor": 0.5}},
            },
        },
    }
    result = validate_research_config(cfg, benchmark_mode="on")
    assert result["status"] == "passed"
    assert result["threshold_selection_on_test"] is False
    assert result["frozen_policy_id"] == "policy_from_development"


def test_frozen_policy_heldout_rejects_missing_development_provenance():
    cfg = {
        "benchmark": {"enabled": True},
        "collective_controller": {
            "enabled": True,
            "sample_partition": "test",
            "sample_size": 0,
            "counterfactual_verification": True,
            "reasoner": {"enabled": False},
            "fixed_policy_counterfactual_evaluation": {
                "enabled": True,
                "policy_id": "policy_x",
                "counterfactual_action": {"action": "EDGE_DOWNWEIGHTING", "parameters": {"factor": 0.5}},
            },
        },
    }
    with pytest.raises(ValueError, match="provenance"):
        validate_research_config(cfg, benchmark_mode="on")

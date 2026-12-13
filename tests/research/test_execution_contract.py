from __future__ import annotations

from pathlib import Path

from app.research.execution_contract import build_execution_contract


def test_execution_contract_records_disabled_and_completed_phases(tmp_path: Path):
    for relative in [
        "integrity/frozen_baseline_integrity.json",
        "environment.json",
        "available_models.json",
        "representation/features.csv",
        "representation/dataset_stats.json",
        "evaluation/split.json",
        "evaluation/model_comparison.csv",
        "evaluation/temporal_protocol_audit.json",
        "evaluation/representation_parity.json",
        "evaluation/score_orientation_audit.csv",
        "evaluation/temporal_episode_roles.csv",
        "evaluation/temporal_episode_interference.csv",
        "evaluation/recovery_adjusted_anomaly_type_comparison.csv",
        "evaluation/recovery_adjusted_overall_comparison.csv",
        "evaluation/recovery_aware_operating_rates.csv",
        "evaluation/score_orientation_stable_clean.csv",
        "baseline/traditional_baseline_scores.csv",
        "models/ml_isolation_forest_scores.csv",
        "collective_controller/collective_controller.json",
        "collective_controller/collective_summary.json",
        "collective_controller/collective_states.jsonl",
        "collective_controller/collective_decisions.csv",
    ]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")

    config = {
        "models": {"ml.isolation_forest": {"enabled": True}},
        "risk_learning": {"enabled": False},
        "mitigation_research": {"enabled": False},
        "ai_twin": {"enabled": False},
        "agentic": {"enabled": False},
        "mitigation_comparison": {"enabled": False},
        "generalization": {"enabled": False, "dataset_paths": []},
        "collective_controller": {
            "enabled": True,
            "sample_partition": "validation",
            "decision_sensitivity": {"enabled": True},
        },
    }
    contract = build_execution_contract(
        run_dir=tmp_path,
        run_id="synthetic",
        config=config,
        benchmark_enabled=True,
        n_windows=134,
        baseline_integrity={"status": "passed", "expected_hashes": 61, "verified_hashes": 61},
        model_results={"ml.isolation_forest": {"fit_audit": {"policy": "chronological_train_only"}}},
        phase_results={
            "risk_learning": {"enabled": False, "status": "disabled"},
            "mitigation": {"enabled": False, "status": "disabled_or_labels_unavailable"},
            "ai_twin": {"enabled": False, "status": "disabled"},
            "agentic": {"enabled": False, "status": "disabled_or_labels_unavailable"},
            "mitigation_comparison": {"enabled": False, "status": "disabled_or_labels_unavailable"},
            "generalization": {"enabled": False, "status": "disabled_or_no_dataset_paths"},
            "collective_controller": {"enabled": True, "status": "complete"},
        },
    )

    assert contract["overall_status"] == "complete"
    assert contract["models"]["ml.isolation_forest"]["status"] == "complete"
    assert contract["phases"]["risk_learning"]["status"] == "disabled"
    assert contract["phases"]["collective_controller"]["status"] == "complete"
    assert contract["controller_evidence_protocol"]["validation_labels_used_for_collective_decision_agreement"] is False
    assert contract["controller_evidence_protocol"]["derived_collective_signals_excluded"] == ["traditional.fusion"]


def test_generalization_ready_does_not_claim_validated_generalization(tmp_path: Path):
    contract = build_execution_contract(
        run_dir=tmp_path,
        run_id="synthetic",
        config={"generalization": {"enabled": True, "dataset_paths": ["external.csv"]}},
        benchmark_enabled=False,
        n_windows=20,
        baseline_integrity={"status": "passed"},
        model_results={},
        phase_results={"generalization": {"enabled": True, "status": "ready"}},
    )
    assert contract["phases"]["generalization"]["status"] == "ready_schema_only"
    assert "not evaluated" in contract["phases"]["generalization"]["reason"]
    assert contract["overall_status"] == "incomplete"
    assert contract["enabled_phases_not_complete"] == ["generalization"]


def test_generalization_schema_ready_status_is_not_claimed_as_evaluation(tmp_path: Path):
    contract = build_execution_contract(
        run_dir=tmp_path,
        run_id="schema-only",
        config={"generalization": {"enabled": True, "dataset_paths": ["external.csv"]}},
        benchmark_enabled=False,
        n_windows=20,
        baseline_integrity={"status": "passed"},
        model_results={},
        phase_results={
            "generalization": {"enabled": True, "status": "schema_ready_not_evaluated"}
        },
    )
    phase = contract["phases"]["generalization"]
    assert phase["status"] == "ready_schema_only"
    assert "not evaluated" in phase["reason"]
    assert contract["overall_status"] == "incomplete"

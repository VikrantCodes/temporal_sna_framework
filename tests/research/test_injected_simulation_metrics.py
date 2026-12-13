from __future__ import annotations
from types import SimpleNamespace

from app.research.injected_timeline_simulation import prediction_row


class Obj:
    def __init__(self, payload): self.payload = payload
    def to_dict(self): return self.payload


def result(event_payload, mitigation_payload=None, action="NO_ACTION"):
    return SimpleNamespace(
        window_id=7,
        snapshot=SimpleNamespace(event_count=24),
        anomaly_event=Obj(event_payload),
        risk=Obj({"risk_score": 0.62, "risk_level": "high"}),
        decision=Obj({"action": action}),
        mitigation=Obj(mitigation_payload or {"action": action, "accepted": True, "cf_evaluated": False}),
    )


def test_prediction_row_reads_flag_from_per_detector_details():
    row = prediction_row(
        result({
            "score": 0.71, "sources": ["zscore", "ewma"],
            "details": {"per_detector": {
                "zscore": {"ready": True, "is_anomaly": True, "score": 0.8},
                "ewma": {"ready": True, "is_anomaly": False, "score": 0.3},
            }},
        }),
        {"positive": 1, "anomaly_types": ["EDGE_BURST"]}, "EDGE_PRUNING",
    )
    assert row["anomaly_flag"] is True
    assert row["detector_sources"] == "zscore;ewma"
    assert row["detector_votes"] == "ewma:normal;zscore:anomaly"
    assert row["ground_truth_positive"] == 1


def test_prediction_row_excludes_warmup_from_binary_metrics():
    row = prediction_row(
        result({"score": 0.0, "sources": [], "details": {"phase": "warmup", "per_detector": {
            "zscore": {"ready": False, "is_anomaly": False},
            "ewma": {"ready": False, "is_anomaly": False},
        }}}, {"action": "NO_ACTION", "accepted": True, "cf_evaluated": False}),
        {"positive": 0, "anomaly_types": []}, "NO_ACTION",
    )
    assert row["anomaly_flag"] is None
    assert row["mitigation_accepted"] is False
    assert row["mitigation_evaluated"] is False


def test_prediction_row_counts_only_counterfactual_accepted_interventions():
    base_event = {"score": 0.8, "sources": ["zscore"], "details": {"per_detector": {"zscore": {"ready": True, "is_anomaly": True}}}}
    accepted = prediction_row(
        result(base_event, {"action": "EDGE_PRUNING", "accepted": True, "cf_evaluated": True}, "EDGE_PRUNING"),
        {"positive": 1, "anomaly_types": ["EDGE_BURST"]}, "EDGE_PRUNING",
    )
    rejected = prediction_row(
        result(base_event, {"action": "EDGE_PRUNING", "accepted": False, "cf_evaluated": True}, "EDGE_PRUNING"),
        {"positive": 1, "anomaly_types": ["EDGE_BURST"]}, "EDGE_PRUNING",
    )
    assert accepted["mitigation_accepted"] is True
    assert rejected["mitigation_accepted"] is False
    assert accepted["mitigation_result_accepted"] is True
    assert rejected["mitigation_result_accepted"] is False
    assert accepted["decision_action_non_no_action"] is True


def test_finalize_reports_metrics_from_only_detector_ready_windows(tmp_path):
    from app.research.injected_timeline_simulation import (
        PreparedInjectedSimulation,
        finalize_injected_simulation,
    )

    artifact_dir = tmp_path / "simulation"
    artifact_dir.mkdir()
    prepared = PreparedInjectedSimulation(
        simulation_id="b" * 32,
        config={},
        events=[],
        records=[],
        ground_truth_by_window={},
        dataset_stats={"total": 0},
        artifact_dir=artifact_dir,
        max_windows=3,
        estimated_windows=3,
    )
    summary = finalize_injected_simulation(
        prepared,
        status="COMPLETED",
        run_id="test-run",
        prediction_rows=[
            {"window_id": 0, "ground_truth_positive": 1, "anomaly_flag": True,
             "mitigation_evaluated": True, "mitigation_accepted": True},
            {"window_id": 1, "ground_truth_positive": 0, "anomaly_flag": False,
             "mitigation_evaluated": False, "mitigation_accepted": False},
            {"window_id": 2, "ground_truth_positive": 1, "anomaly_flag": None,
             "mitigation_evaluated": False, "mitigation_accepted": False},
        ],
    )
    metrics = summary["synthetic_detection_metrics"]
    assert metrics["n_evaluable_windows"] == 2
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (1, 0, 1, 0)
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert (artifact_dir / "pipeline_window_results.csv").is_file()
    assert (artifact_dir / "report.md").is_file()


def test_raw_pipeline_acceptance_is_separate_from_counterfactual_verified_acceptance():
    base_event = {"score": 0.8, "sources": ["zscore"], "details": {"per_detector": {"zscore": {"ready": True, "is_anomaly": True}}}}
    row = prediction_row(
        result(base_event, {"action": "EDGE_PRUNING", "accepted": True, "cf_evaluated": False}, "EDGE_PRUNING"),
        {"positive": 1, "anomaly_types": ["EDGE_BURST"]}, "EDGE_PRUNING",
    )
    # Mirrors the production Pipeline run counter versus the stricter report rule.
    assert row["mitigation_result_accepted"] is True
    assert row["mitigation_evaluated"] is False
    assert row["mitigation_accepted"] is False


def test_final_summary_separates_raw_and_counterfactual_accepted_counts(tmp_path):
    from app.research.injected_timeline_simulation import PreparedInjectedSimulation, finalize_injected_simulation

    artifact_dir = tmp_path / "simulation"
    artifact_dir.mkdir()
    prepared = PreparedInjectedSimulation(
        simulation_id="c" * 32, config={}, events=[], records=[], ground_truth_by_window={},
        dataset_stats={"total": 3}, artifact_dir=artifact_dir, max_windows=3, estimated_windows=3,
    )
    summary = finalize_injected_simulation(
        prepared, status="COMPLETED", run_id="test-run",
        prediction_rows=[
            {"window_id": 0, "ground_truth_positive": 1, "anomaly_flag": True,
             "decision_action": "EDGE_PRUNING", "decision_action_non_no_action": True,
             "mitigation_result_accepted": True, "mitigation_evaluated": False, "mitigation_accepted": False},
            {"window_id": 1, "ground_truth_positive": 0, "anomaly_flag": False,
             "decision_action": "NO_ACTION", "decision_action_non_no_action": False,
             "mitigation_result_accepted": True, "mitigation_evaluated": True, "mitigation_accepted": True},
            {"window_id": 2, "ground_truth_positive": 0, "anomaly_flag": None,
             "decision_action": "NO_ACTION", "decision_action_non_no_action": False,
             "mitigation_result_accepted": False, "mitigation_evaluated": False, "mitigation_accepted": False},
        ],
    )
    counts = summary["counts"]
    assert counts["mitigation_proposed_windows"] == 1
    assert counts["pipeline_mitigation_accepted_windows"] == 2
    assert counts["mitigation_evaluated_windows"] == 1
    assert counts["mitigation_accepted_windows"] == 1
    assert "intentionally distinct" in (artifact_dir / "report.md").read_text(encoding="utf-8")

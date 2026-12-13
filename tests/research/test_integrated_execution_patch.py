from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

from app.research.integrated_quality import (
    IncrementalStreamObserver,
    counterfactual_summary,
    expected_calibration_error,
    moving_block_bootstrap_skill,
    strict_counterfactual_status,
)
from app.models.registry import list_models, register_enabled_reference_models


def test_counterfactual_raw_vs_strict_are_separate():
    rows = [
        {"action": "NO_ACTION", "accepted": True, "cf_evaluated": False},
        {"action": "EDGE_DOWNWEIGHTING", "accepted": True, "cf_evaluated": True,
         "baseline_score": .8, "counterfactual_score": .6, "reduction": .2,
         "mitigation_score": .8},
        {"action": "EDGE_PRUNING", "accepted": True, "cf_evaluated": True,
         "baseline_score": .8, "counterfactual_score": .9, "reduction": -.1,
         "mitigation_score": .8},
    ]
    s0 = strict_counterfactual_status(rows[0])
    s1 = strict_counterfactual_status(rows[1])
    s2 = strict_counterfactual_status(rows[2])
    assert s0["raw_accepted"] and not s0["counterfactual_evaluated"] and not s0["strict_verified_accept"]
    assert s1["strict_verified_accept"]
    assert not s2["strict_verified_accept"]
    summary = counterfactual_summary(rows)
    assert summary["raw_accepted_count"] == 3
    assert summary["counterfactual_evaluated_count"] == 2
    assert summary["strict_verified_accept_count"] == 1
    assert summary["accepted_without_counterfactual_count"] == 1


def test_counterfactual_nested_csv_payload_is_supported():
    row = {"counterfactual": {"action": "EDGE_DOWNWEIGHTING", "accepted": True,
        "cf_evaluated": True, "baseline_score": 1.0, "counterfactual_score": .5,
        "reduction": .5, "mitigation_score": .75}}
    status = strict_counterfactual_status(row)
    assert status["strict_verified_accept"]


def test_stream_observer_single_pass_metrics_and_capture():
    dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    events = [
        SimpleNamespace(source_node="a", target_node="b", timestamp=dt),
        SimpleNamespace(source_node="a", target_node="b", timestamp=dt),
        SimpleNamespace(source_node="b", target_node="c", timestamp=dt),
    ]
    observer = IncrementalStreamObserver(capture_events=True)
    assert len(list(observer.observe_iter(iter(events)))) == 3
    report = observer.summary()
    assert report["events_observed"] == 3
    assert report["unique_directed_edges"] == 2
    assert report["duplicate_edge_events"] == 1
    assert report["unique_nodes"] == 3
    assert report["observed_events_per_second"] is not None
    assert len(observer.captured_events) == 3


def test_moving_block_bootstrap_skill_gate_uses_paired_windows():
    rng = np.random.default_rng(7)
    y = np.cumsum(rng.normal(size=(80, 3)), axis=0)
    persistence = np.vstack([y[0], y[:-1]])
    prediction = 0.2 * persistence + 0.8 * y
    report = moving_block_bootstrap_skill(y, prediction, persistence, n_bootstrap=250, block_length=4, seed=9)
    assert report["status"] == "complete_descriptive"
    assert report["ci_low"] <= report["ci_high"]
    assert report["skill"] > 0
    assert report["n_windows"] == 80


def test_calibration_proxy_reports_sample_count_without_claiming_probability():
    out = expected_calibration_error([0, 0, 1, 1], [.1, .2, .8, .9], n_bins=4)
    assert out["n"] == 4
    assert out["brier"] < .05
    assert out["status"] == "descriptive_only_unless_score_is_probability"


def test_reference_models_are_config_gated_and_registered():
    names = [
        "ml.midas_edge_stream_reference",
        "gnn.tgat_temporal_reference",
        "gnn.dominant_feature_reconstruction_reference",
    ]
    configs = {n: {"enabled": True, "family": "reference"} for n in names}
    from app.models import registry as registry_module
    previous = {name: registry_module._REGISTRY.get(name) for name in names}
    loaded = register_enabled_reference_models(configs)
    try:
        assert sorted(loaded) == sorted(names)
        available = {x["name"] for x in list_models()}
        assert set(names).issubset(available)
    finally:
        for name, value in previous.items():
            if value is None: registry_module._REGISTRY.pop(name, None)
            else: registry_module._REGISTRY[name] = value


def test_cascade_mitigation_comparison_is_explicitly_simulation_only():
    import networkx as nx
    from app.research.cascade_simulation import compare_cascade_actions
    graph = nx.DiGraph()
    graph.add_edges_from([("a", "b"), ("b", "c"), ("c", "d"), ("a", "e"), ("e", "f")])
    report = compare_cascade_actions(graph, ["a"], trials=100, default_probability=1.0, seed=4)
    assert report["status"] == "complete_simulation_only"
    assert report["real_outcome_data_used"] is False
    assert len(report["scenarios"]) == 3
    assert all(row["simulated_outcome_not_observed"] for row in report["scenarios"])


def test_agent_roles_remain_advisory_and_auditor_does_not_claim_observed_harm():
    from app.agent.agent_roles import InvestigatorAgent, PolicyAgent, AuditorAgent
    investigation = InvestigatorAgent().investigate(3, {"z_score": 4.0, "degree_delta": 2.0}, candidates=["n1", "n2"])
    assert investigation.window_id == 3
    policy = PolicyAgent().decide("high", investigation.confidence, human_approval_required=True)
    assert policy["executed"] is False
    assert policy["requires_human_approval"] is True
    audit = AuditorAgent().audit_counterfactual({
        "cf_evaluated": True, "baseline_score": 1.0, "counterfactual_score": 0.6,
    })
    assert audit["status"] == "simulation_score_proxy_only"
    assert audit["simulated_anomaly_score_reduction"] == 0.4
    assert audit["observed_harm_reduction"] is None
    assert audit["causal_claim_allowed"] is False
    blocked = AuditorAgent().audit_counterfactual(None)
    assert blocked["status"] == "blocked_no_counterfactual_result"


def test_confirmatory_code_roster_covers_agent_roles_and_model_implementation():
    from app.research.confirmatory_holdout import project_code_paths
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    paths = set(project_code_paths(root))
    assert "app/research/agentic.py" in paths
    assert "app/agent/agent_roles.py" in paths
    assert "app/models/ml/midas_stream.py" in paths
    assert "app/research/orchestrator.py" in paths
    assert "scripts/run_confirmatory_holdout.py" in paths


def test_local_agentic_evaluator_integrates_investigator_policy_auditor_roles(tmp_path, monkeypatch):
    from datetime import timedelta
    from types import SimpleNamespace
    import pandas as pd
    import app.research.agentic as agentic_module
    from app.agent.action_schema import ActionDecision
    from app.features.feature_vector import FeatureVector

    class FakeMonitoringAgent:
        def __init__(self, config):
            self.config = config

        def decide(self, event, risk, node_deltas):
            return ActionDecision(
                window_id=int(event.window_id), action="NO_ACTION", targets=[],
                parameters={}, reason="test stub", confidence=0.5, source="fallback",
            )

        def stats(self):
            return {"llm_calls": 0, "llm_success": 0, "fallback": 0}

    class FakeArtifacts:
        def __init__(self, root):
            self.run_dir = root
            self.last_frame = None
            self.json_records = {}

        def write_dataframe(self, name, frame, section):
            self.last_frame = frame.copy()
            target = self.run_dir / section / name
            target.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(target, index=False)

        def write_json(self, name, payload, section):
            self.json_records[(section, name)] = payload
            target = self.run_dir / section / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(__import__("json").dumps(payload, default=str), encoding="utf-8")

    monkeypatch.setattr(agentic_module, "MonitoringAgent", FakeMonitoringAgent)
    artifacts = FakeArtifacts(tmp_path)
    evaluator = agentic_module.LocalAgenticEvaluator({
        "sample_size": 4,
        "counterfactual_check": False,
        "lm_studio": {"enabled": True, "base_url": "http://127.0.0.1:1234"},
    }, artifacts)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    features = [
        FeatureVector(
            window_id=i, start_time=start + timedelta(minutes=15*i),
            end_time=start + timedelta(minutes=15*(i+1)),
            scalars={"z_degree": float(i), "delta_edges": float(i % 3)},
            node_deltas={"top_degree_increase": [{"node": f"n{i}", "delta": float(i+1)}]},
            meta={"num_nodes": 2, "num_edges": 1},
        ) for i in range(8)
    ]
    events = [SimpleNamespace(window_id=i, score=float(i)) for i in range(8)]
    risks = [SimpleNamespace(risk_level="medium") for _ in range(8)]
    labels = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=int)
    summary = evaluator.run(
        features, [None]*8, events, risks, labels, np.arange(8),
        sna_engine=None, extractor=None,
        anomaly_config={"detectors": {
            "zscore": {"enabled": False}, "ewma": {"enabled": False},
            "isolation_forest": {"enabled": False},
        }},
        mitigation_config={},
    )
    assert summary["agent_roles"]["enabled"] is True
    assert summary["agent_roles"]["investigator_rows"] == len(artifacts.last_frame)
    assert summary["agent_roles"]["reinforcement_learning_trained"] is False
    role = artifacts.last_frame.iloc[0]["agent_roles"]
    assert role["investigator"]["confidence_semantics"] == "heuristic_uncalibrated_not_a_probability"
    assert role["policy_recommendation"]["executed"] is False
    assert role["auditor"]["status"] == "blocked_no_counterfactual_result"
    assert summary["inference_trace"]["successful_local_inference_observed"] is False

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from app.features.feature_vector import FeatureVector
from app.graph.graph_state import GraphSnapshot
from app.research.action_selection import ActionCandidate
from app.research.artifacts import ArtifactManager
from app.research.collective_runtime import (
    CollectiveControllerExperiment,
    LMStudioCollectiveReasoner,
)
from app.research.state import CollectiveState


class FakeLMClient:
    def __init__(self, payload: str):
        self.payload = payload
        self.calls = []

    def chat(self, system: str, user: str):
        self.calls.append((system, user))
        return self.payload


class TinySNA:
    def to_dict(self):
        return {"num_nodes": 3, "num_edges": 2, "network": {"density": 0.3}}


class TinyRisk:
    def to_dict(self):
        return {"window_id": 0, "risk_score": 0.9, "risk_level": "critical", "factors": {}}


def _state():
    return CollectiveState(
        window_id=3,
        detector_evidence=(),
        risk_state={"risk_score": 0.8, "risk_level": "high"},
    )


def test_local_reasoner_returns_only_a_supplied_candidate_and_rationale():
    candidate = ActionCandidate(
        candidate_id="w3:NODE_ACTIVITY_THROTTLING:1",
        action="NODE_ACTIVITY_THROTTLING",
        targets=("n1",),
        parameters={"max_out_edges": 5},
        reason="candidate",
    )
    client = FakeLMClient(json.dumps({"candidate_id": candidate.candidate_id, "rationale": "high agreement"}))
    reasoner = LMStudioCollectiveReasoner({"enabled": True, "base_url": "http://127.0.0.1:1234"}, client=client)
    result = reasoner.select_action(_state(), [candidate])
    assert result == {"candidate_id": candidate.candidate_id, "rationale": "high agreement"}
    assert reasoner.stats()["success_rate"] == 1.0
    sent = json.loads(client.calls[0][1])
    assert "label" not in sent["collective_state"]


def test_local_reasoner_rejects_nonlocal_endpoint_and_invented_candidate():
    with pytest.raises(ValueError, match="local-only"):
        LMStudioCollectiveReasoner({"enabled": True, "base_url": "https://example.com"})
    candidate = ActionCandidate(
        candidate_id="w3:NO_ACTION",
        action="NO_ACTION",
        targets=(),
        parameters={},
        reason="safe abstention",
    )
    reasoner = LMStudioCollectiveReasoner(
        {"enabled": True, "base_url": "http://127.0.0.1:1234"},
        client=FakeLMClient('{"candidate_id":"invented"}'),
    )
    with pytest.raises(ValueError, match="outside the allowed catalog"):
        reasoner.select_action(_state(), [candidate])
    assert reasoner.stats()["failures"] == 1


def _contains_key(obj, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(_contains_key(v, key) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_key(v, key) for v in obj)
    return False


def test_collective_controller_is_wired_to_real_window_outputs_without_label_leakage(tmp_path):
    n = 30
    start = datetime(2012, 7, 1, tzinfo=timezone.utc)
    graph = nx.DiGraph()
    graph.add_edge("n1", "n2", weight=1.0)
    graph.add_edge("n1", "n3", weight=1.0)

    feature_vectors = []
    snapshots = []
    events = []
    risks = []
    sna_features = []
    for i in range(n):
        t0 = start + timedelta(minutes=15 * i)
        feature_vectors.append(FeatureVector(
            window_id=i,
            start_time=t0,
            end_time=t0 + timedelta(minutes=15),
            scalars={"net_num_nodes": 3.0, "net_num_edges": 2.0, "delta_num_edges": float(i % 3)},
            node_deltas={"top_degree_increase": [{"node": "n1", "delta_degree": 1.0}]},
            meta={"num_nodes": 3, "num_edges": 2, "mode": "cumulative"},
        ))
        snapshots.append(GraphSnapshot(
            window_id=i,
            start_time=t0,
            end_time=t0 + timedelta(minutes=15),
            mode="cumulative",
            graph=graph.copy(),
            event_count=2,
        ))
        events.append(SimpleNamespace(
            window_id=i,
            score=float(i / max(n - 1, 1)),
            start_time=t0,
            end_time=t0 + timedelta(minutes=15),
            sources=["zscore", "ewma"],
            level="network",
            risk="high",
            top_features=[{"name": "net_num_edges", "z": 4.0}],
            affected_nodes=["n1"],
            details={"per_detector": {"zscore": {"is_anomaly": i > 15}}},
        ))
        risks.append(TinyRisk())
        sna_features.append(TinySNA())

    labels = np.array([0] * 26 + [1] * 4, dtype=float)
    annotations = [
        {"window_id": i, "anomaly_types": (["TEMPORAL_DRIFT"] if labels[i] else []), "partitions": ["test"] if i >= 20 else ["train"]}
        for i in range(n)
    ]
    scores = np.linspace(0.01, 0.99, n)
    decisions = (scores > 0.5).astype(int)
    score_map = {
        "traditional.zscore": scores,
        "traditional.fusion": scores,
        "ml.isolation_forest": scores,
        "gnn.temporal_gnn": scores,
    }
    decision_map = {name: decisions for name in score_map}
    family_map = {
        "traditional.zscore": "traditional",
        "traditional.fusion": "traditional",
        "ml.isolation_forest": "ml",
        "gnn.temporal_gnn": "gnn",
    }
    status_map = {name: "complete" for name in score_map}
    thresholds = {name: 0.5 for name in score_map}

    artifacts = ArtifactManager(tmp_path / "research_runs", "collective-runtime-test")
    result = CollectiveControllerExperiment({
        "enabled": True,
        "sample_size": 8,
        "counterfactual_verification": False,
        "reasoner": {"enabled": False},
        "decision_sensitivity": {
            "enabled": True,
            "grid": {
                "action_score_threshold": [0.60, 0.80],
                "no_action_score_threshold": [0.20],
                "min_decision_agreement": [0.50],
                "min_risk_score": [0.35],
                "risk_gate_mode": ["level_and_score"],
                "risk_gate_order": ["score_first"],
            },
        },
    }, artifacts).run(
        feature_vectors=feature_vectors,
        snapshots=snapshots,
        sna_features=sna_features,
        events=events,
        risks=risks,
        labels=labels,
        train_reference_idx=np.arange(20),
        test_idx=np.arange(20, 30),
        annotations=annotations,
        detector_scores=score_map,
        detector_decisions=decision_map,
        detector_thresholds=thresholds,
        detector_families=family_map,
        detector_status=status_map,
        builder=SimpleNamespace(sna=None, features=None),
        anomaly_config={},
        mitigation_config={},
    )
    assert result["status"] == "complete"
    assert result["sample_size"] == 8
    assert result["labels_excluded_from_collective_state"] is True
    assert result["actions_executed"] is False
    assert result["decision_sensitivity"]["status"] == "complete"
    assert result["decision_sensitivity"]["policy_variant_count"] == 2
    sensitivity_path = artifacts.run_dir / "collective_controller" / "decision_sensitivity" / "decision_sensitivity_summary.csv"
    assert sensitivity_path.exists()
    import pandas as pd
    sensitivity_df = pd.read_csv(sensitivity_path)
    assert set(sensitivity_df["sample_partition"]) == {"test"}
    assert sensitivity_df["actions_executed"].eq(False).all()

    state_path = artifacts.run_dir / "collective_controller" / "collective_states.jsonl"
    saved_states = [json.loads(line) for line in state_path.read_text().splitlines()]
    assert len(saved_states) == 8
    assert not any(_contains_key(state, "label") for state in saved_states)

    decisions_path = artifacts.run_dir / "collective_controller" / "collective_decisions.csv"
    import pandas as pd
    decisions_df = pd.read_csv(decisions_path)
    # Labels only appear in the separate evaluation table, not the state or LLM payload.
    assert "label" in decisions_df.columns
    assert decisions_df["label"].isin([0, 1]).all()
    assert set(decisions_df["sample_role"]).issubset({
        "positive_family_stratified", "positive_spread_fallback", "positive_spread",
        "negative_hard", "negative_spread", "unspecified"
    })

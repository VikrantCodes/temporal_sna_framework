from __future__ import annotations

from app.research.decision_policy import DEFER, MITIGATE, NO_ACTION
from app.research.decision_sensitivity import sweep_policy_states, policy_decision_from_record, evaluate_fixed_policy_records
from app.research.evidence import DetectorEvidence
from app.research.evidence_fusion import EvidenceFusion
from app.research.state import CollectiveState


def _state(window_id: int, score: float, risk_score: float, risk_level: str) -> CollectiveState:
    evidence = tuple(
        DetectorEvidence(
            window_id=window_id,
            model_name=name,
            family=family,
            raw_score=score,
            normalized_score=score,
            decision=True if score >= 0.5 else False,
            score_comparable=True,
        )
        for name, family in (
            ("traditional.zscore", "traditional"),
            ("ml.isolation_forest", "ml"),
            ("gnn.temporal_gnn", "gnn"),
        )
    )
    state = CollectiveState(
        window_id=window_id,
        detector_evidence=evidence,
        risk_state={"risk_score": risk_score, "risk_level": risk_level},
        mitigation_context={"target_candidates": ["n1"]},
        metadata={"benchmark_labels_excluded": True},
    )
    return state.with_fusion(EvidenceFusion().combine(evidence, window_id=window_id))


def _single_axis_grid():
    return {
        "action_score_threshold": [0.60, 0.80],
        "no_action_score_threshold": [0.30],
        "min_decision_agreement": [0.50],
        "min_risk_score": [0.35],
        "risk_gate_mode": ["level_and_score"],
        "risk_gate_order": ["score_first"],
    }


def test_sensitivity_sweeps_identical_windows_and_cf_panel_is_fixed_action():
    states = [_state(10, .90, .90, "critical"), _state(11, .70, .10, "low")]

    def verifier(state, candidate):
        return {
            "cf_evaluated": True,
            "accepted": True,
            "reduction_ratio": .20,
            "reduction_pct": 20.0,
            "mitigation_score": .15,
            "intervention_cost": .05,
            "action": candidate.action,
        }

    rows, summaries, panel = sweep_policy_states(
        states,
        labels_by_window={10: 0, 11: 1},
        evaluation_by_window={10: {"family": "clean"}, 11: {"family": "EDGE_BURST"}},
        grid=_single_axis_grid(),
        verifier=verifier,
    )
    assert len(summaries) == 2
    assert len(rows) == 4
    # Only the strong-evidence/high-risk window proposes mitigation in this grid.
    assert {r["window_id"] for r in panel} == {10}
    proposal = [r for r in rows if r["window_id"] == 10 and r["policy_decision"] == MITIGATE]
    assert len(proposal) == 2
    assert all(r["cf_evaluated"] is True and r["cf_accepted"] is True for r in proposal)
    # The counterfactual can pass on a clean-labeled window: it is not a truth check.
    assert all(r["label"] == 0 for r in proposal)
    assert all(r["execution_performed"] is False for r in proposal)
    assert all("label" not in s.to_dict() for s in states)
    assert all(s["counterfactual_is_not_correctness_evidence"] for s in summaries)


def test_ground_truth_labels_do_not_change_policy_decisions_or_cf_sampling():
    states = [_state(10, .90, .90, "critical"), _state(11, .70, .10, "low")]
    kwargs = {"grid": _single_axis_grid()}
    a, _, panel_a = sweep_policy_states(states, labels_by_window={10: 0, 11: 1}, **kwargs)
    b, _, panel_b = sweep_policy_states(states, labels_by_window={10: 1, 11: 0}, **kwargs)
    cols = ["policy_id", "window_id", "policy_decision", "policy_reason"]
    assert [{k: r[k] for k in cols} for r in a] == [{k: r[k] for k in cols} for r in b]
    assert [(x["window_id"], x["counterfactual_action"]) for x in panel_a] == [(x["window_id"], x["counterfactual_action"]) for x in panel_b]


def test_unavailable_verifier_is_explicit_and_never_accepted():
    states = [_state(10, .90, .90, "critical")]
    rows, summaries, panel = sweep_policy_states(states, grid={
        "action_score_threshold": [.60],
        "no_action_score_threshold": [.30],
        "min_decision_agreement": [.50],
        "min_risk_score": [.35],
        "risk_gate_mode": ["level_and_score"],
        "risk_gate_order": ["score_first"],
    })
    assert rows[0]["policy_decision"] == MITIGATE
    assert rows[0]["cf_evaluated"] is False
    assert rows[0]["cf_accepted"] is None
    assert panel[0]["cf_status"] == "verifier_not_configured"
    assert summaries[0]["counterfactual_coverage"] == 0.0


def test_threshold_gates_use_defer_not_a_false_claim_of_evidence_acquisition():
    state = _state(10, .50, .90, "critical")
    rows, summaries, _ = sweep_policy_states([state], grid={
        "action_score_threshold": [.70],
        "no_action_score_threshold": [.30],
        "min_decision_agreement": [.50],
        "min_risk_score": [.35],
        "risk_gate_mode": ["level_and_score"],
        "risk_gate_order": ["score_first"],
    })
    assert rows[0]["policy_decision"] == DEFER
    assert rows[0]["policy_reason"] == "evidence_in_uncertain_region"
    assert summaries[0]["defer_rate"] == 1.0


def test_fixed_policy_replays_saved_state_and_joins_labels_only_after_deciding():
    state = _state(42, .90, .90, "critical")
    config = {
        "min_available_detectors": 2,
        "min_comparable_scores": 2,
        "action_score_threshold": .70,
        "no_action_score_threshold": .30,
        "min_decision_agreement": .67,
        "min_risk_score": .35,
        "actionable_risk_levels": ["medium", "high", "critical"],
        "risk_gate_mode": "level_and_score",
        "risk_gate_order": "score_first",
    }
    serialized = state.to_dict()
    decision = policy_decision_from_record(serialized, config)
    assert decision["decision"] == MITIGATE
    assert "label" not in serialized
    rows, summary = evaluate_fixed_policy_records(
        [serialized], {42: 0}, config, {42: {"family": "clean", "sample_partition": "test"}}
    )
    assert rows[0]["policy_decision"] == MITIGATE
    assert rows[0]["label"] == 0
    assert summary["gate_pass_precision"] == 0.0
    assert summary["n_clean"] == 1
    assert summary["policy_thresholds_tuned_on_this_data"] is False
    assert summary["actions_executed"] is False

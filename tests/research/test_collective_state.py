from __future__ import annotations

import json

import pytest

from app.research.action_selection import ActionSelector
from app.research.controller import CollectiveDecisionController
from app.research.decision_policy import DecisionPolicy, MORE_EVIDENCE, MITIGATE, MITIGATE_PROPOSED, NO_ACTION, DEFER
from app.research.evidence import DetectorEvidence
from app.research.evidence_fusion import EvidenceFusion
from app.research.state import CollectiveState
from app.research.state_memory import StateMemory


def _evidence(name: str, decision: bool, score: float = 0.82) -> DetectorEvidence:
    return DetectorEvidence(
        window_id=20,
        model_name=name,
        family="test",
        raw_score=score * 10,
        normalized_score=score,
        decision=decision,
        confidence=0.9,
        calibration_status="validation_calibrated",
        score_comparable=True,
    )


def _state(*, targets=None, risk_score=0.8, risk_level="high", evidence=None) -> CollectiveState:
    return CollectiveState(
        window_id=20,
        timestamp="2012-07-01T05:00:00Z",
        temporal_context={"history_windows": 8, "persistence": 0.8},
        graph_context={"num_nodes": 30, "num_edges": 70},
        detector_evidence=tuple(evidence or [
            _evidence("zscore", True),
            _evidence("ewma", True),
            _evidence("lstm", True, 0.78),
        ]),
        risk_state={"risk_score": risk_score, "risk_level": risk_level},
        mitigation_context={"target_candidates": ["n1", "n2"] if targets is None else targets},
    )


def test_evidence_rejects_non_comparable_score_flag_without_score():
    with pytest.raises(ValueError, match="requires normalized_score"):
        DetectorEvidence(1, "model", "ml", score_comparable=True)


def test_fusion_excludes_scores_not_marked_comparable_and_tracks_disagreement():
    evidence = [
        _evidence("a", True, 0.8),
        _evidence("b", False, 0.6),
        DetectorEvidence(
            window_id=20, model_name="raw_only", family="ml", raw_score=999,
            normalized_score=0.99, decision=True, score_comparable=False,
        ),
    ]
    fused = EvidenceFusion().combine(evidence)
    assert fused.window_id == 20
    assert fused.score_detector_count == 2
    assert fused.comparable_model_names == ("a", "b")
    assert fused.uncalibrated_score_count == 1
    assert fused.comparable_score_mean == pytest.approx(0.7)
    # The two traditional/test-family models collectively have the same total
    # voting weight as the single ML-family model; family duplication is balanced.
    assert fused.decision_agreement == pytest.approx(0.75)
    assert fused.decision_disagreement == pytest.approx(0.25)


def test_fusion_balances_detector_families_instead_of_overcounting_traditional_models():
    evidence = [
        DetectorEvidence(20, "traditional.zscore", "traditional", normalized_score=0.9, decision=True, score_comparable=True),
        DetectorEvidence(20, "traditional.ewma", "traditional", normalized_score=0.9, decision=True, score_comparable=True),
        DetectorEvidence(20, "traditional.fusion", "traditional", normalized_score=0.9, decision=True, score_comparable=True),
        DetectorEvidence(20, "ml.isolation_forest", "ml", normalized_score=0.1, decision=False, score_comparable=True),
    ]
    fused = EvidenceFusion().combine(evidence)
    # The traditional family contributes one family-average, just like ML;
    # three traditional implementations should not outweigh a single family.
    assert fused.comparable_score_mean == pytest.approx(0.5)
    assert fused.alert_rate == pytest.approx(0.5)
    assert fused.decision_agreement == pytest.approx(0.5)


def test_fusion_rejects_mixed_window_ids():
    with pytest.raises(ValueError, match="multiple windows"):
        EvidenceFusion().combine([_evidence("a", True), DetectorEvidence(21, "b", "ml")])


def test_policy_asks_for_more_evidence_when_scores_not_comparable():
    state = _state(evidence=[
        DetectorEvidence(20, "a", "ml", raw_score=100, decision=True),
        DetectorEvidence(20, "b", "dl", raw_score=200, decision=True),
    ])
    state = state.with_fusion(EvidenceFusion().combine(state.detector_evidence))
    decision = DecisionPolicy().decide(state)
    assert decision.decision == DEFER
    assert decision.decision == MORE_EVIDENCE  # compatibility alias serializes as DEFER


def test_risk_gate_mode_and_order_are_explicit_sensitivity_dimensions():
    evidence = [_evidence("a", True, .65), _evidence("b", True, .65), _evidence("c", True, .65)]
    state = _state(evidence=evidence, risk_score=.10, risk_level="low")
    state = state.with_fusion(EvidenceFusion().combine(evidence))
    score_first = DecisionPolicy({
        "action_score_threshold": .70, "no_action_score_threshold": .30,
        "risk_gate_order": "score_first", "risk_gate_mode": "level_and_score",
    }).decide(state)
    risk_first = DecisionPolicy({
        "action_score_threshold": .70, "no_action_score_threshold": .30,
        "risk_gate_order": "risk_first", "risk_gate_mode": "level_and_score",
    }).decide(state)
    assert score_first.decision == DEFER
    assert risk_first.decision == NO_ACTION


def test_risk_gate_modes_change_only_the_research_gate_not_traditional_risk():
    evidence = [_evidence("a", True, .90), _evidence("b", True, .90), _evidence("c", True, .90)]
    state = _state(evidence=evidence, risk_score=.90, risk_level="low")
    state = state.with_fusion(EvidenceFusion().combine(evidence))
    assert DecisionPolicy({"risk_gate_mode": "score_only"}).decide(state).decision == MITIGATE
    assert DecisionPolicy({"risk_gate_mode": "level_only"}).decide(state).decision == NO_ACTION


def test_policy_does_not_mitigate_when_detector_decisions_disagree():
    evidence = [_evidence("a", True, .9), _evidence("b", False, .8), _evidence("c", False, .8)]
    state = _state(evidence=evidence)
    state = state.with_fusion(EvidenceFusion().combine(evidence))
    assert DecisionPolicy({"min_decision_agreement": .8}).decide(state).decision == MORE_EVIDENCE


def test_policy_returns_no_action_when_evidence_is_low():
    evidence = [_evidence("a", False, .1), _evidence("b", False, .2)]
    state = _state(evidence=evidence)
    state = state.with_fusion(EvidenceFusion().combine(evidence))
    assert DecisionPolicy().decide(state).decision == NO_ACTION


def test_action_selector_needs_grounded_targets_for_interventions():
    state = _state(targets=[])
    fusion = EvidenceFusion().combine(state.detector_evidence)
    state = state.with_fusion(fusion)
    decision = DecisionPolicy().decide(state)
    candidates = ActionSelector().generate(state, decision)
    assert len(candidates) == 1
    assert candidates[0].action == "NO_ACTION"
    assert candidates[0].parameters["controller_outcome"] == MORE_EVIDENCE


def test_controller_requires_candidate_selection_and_counterfactual_verification(tmp_path):
    state = _state()
    memory = StateMemory(tmp_path / "state_memory.jsonl")

    # Without a reasoner, the controller only returns auditable candidates.
    pending = CollectiveDecisionController(memory=memory).process(state)
    assert pending.status == "reasoner_not_configured_candidates_only"
    assert pending.execution_performed is False

    # Fake adapters test policy orchestration without calling LM Studio or mutating a graph.
    def reasoner(current_state, candidates):
        return next(c.candidate_id for c in candidates if c.action == "NODE_ACTIVITY_THROTTLING")

    def verifier(current_state, candidate):
        return {"cf_evaluated": True, "accepted": True, "reduction_ratio": 0.2, "mitigation_score": 0.15}

    ctl = CollectiveDecisionController(reasoner=reasoner, verifier=verifier, memory=memory)
    result = ctl.process(state)
    assert result.status == "counterfactual_accepted_not_executed"
    assert result.final_decision == MITIGATE_PROPOSED
    assert result.execution_performed is False
    assert result.counterfactual["ground_truth_used_for_acceptance"] is False
    assert result.selected_action["action"] == "NODE_ACTIVITY_THROTTLING"
    assert result.execution_performed is False

    recent = memory.recent(limit=2)
    assert len(recent) == 2
    assert all("label" not in row for row in recent)
    disk = [json.loads(line) for line in (tmp_path / "state_memory.jsonl").read_text().splitlines()]
    assert disk[-1]["status"] == "counterfactual_accepted_not_executed"


def test_controller_does_not_accept_legacy_true_on_a_skipped_counterfactual():
    state = _state()
    def reasoner(_, candidates):
        return next(c.candidate_id for c in candidates if c.action == "NODE_ACTIVITY_THROTTLING")
    ctl = CollectiveDecisionController(
        reasoner=reasoner,
        verifier=lambda *_: {"cf_evaluated": False, "accepted": True},
    )
    result = ctl.process(state)
    assert result.final_decision == DEFER
    assert result.status == "counterfactual_result_inconclusive"
    assert result.counterfactual["accepted"] is None  # skipped CF cannot carry legacy accepted=True
    assert result.counterfactual["ground_truth_used_for_acceptance"] is False
    assert result.execution_performed is False


def test_controller_rejects_non_admissible_reasoner_output():
    state = _state()
    ctl = CollectiveDecisionController(reasoner=lambda *_: {"action": "INVENTED_ACTION"})
    result = ctl.process(state)
    assert result.status == "reasoner_output_rejected"
    assert result.execution_performed is False


def test_controller_requires_counterfactual_acceptance_before_reporting_mitigation():
    state = _state()
    def reasoner(_, candidates):
        return next(c.candidate_id for c in candidates if c.action == "NODE_ACTIVITY_THROTTLING")
    ctl = CollectiveDecisionController(reasoner=reasoner, verifier=lambda *_: {"cf_evaluated": True, "accepted": False})
    result = ctl.process(state)
    assert result.status == "counterfactual_rejected"
    assert result.final_decision == NO_ACTION
    assert result.execution_performed is False

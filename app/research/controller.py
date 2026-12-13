"""Research-only collective-state decision controller.

This controller is an orchestration seam, not an automatic production actuator.
It does not modify the frozen pipeline, call the network's production pipeline,
or execute a selected action. Optional reasoner/verifier adapters must be
explicitly supplied by the caller; counterfactual verification should use the
existing MitigationEngine on a graph copy.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from typing import Any, Callable, Mapping

from app.research.action_selection import ActionCandidate, ActionSelector
from app.research.decision_policy import DecisionPolicy, PolicyDecision, MITIGATE, NO_ACTION, DEFER, MITIGATE_PROPOSED
from app.research.evidence_fusion import EvidenceFusion
from app.research.state import CollectiveState
from app.research.state_memory import StateMemory


@dataclass(frozen=True)
class ControllerResult:
    window_id: int
    policy_decision: Mapping[str, Any]
    final_decision: str
    status: str
    candidates: tuple[Mapping[str, Any], ...]
    selected_action: Mapping[str, Any] | None = None
    counterfactual: Mapping[str, Any] | None = None
    execution_performed: bool = False
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["candidates"] = [dict(x) for x in self.candidates]
        payload["notes"] = list(self.notes)
        payload["policy_decision"] = dict(self.policy_decision)
        payload["selected_action"] = dict(self.selected_action) if self.selected_action else None
        payload["counterfactual"] = dict(self.counterfactual) if self.counterfactual else None
        return payload


Reasoner = Callable[[CollectiveState, list[ActionCandidate]], Any]
Verifier = Callable[[CollectiveState, ActionCandidate], Mapping[str, Any]]


class CollectiveDecisionController:
    """Compose evidence fusion, policy gate, candidate selection and verification.

    The default behavior is deliberately non-actuating. When there is no
    reasoner, it returns candidates for audit. When there is no verifier, a
    selected action remains unverified and is not considered accepted.
    """

    def __init__(
        self,
        *,
        fusion: EvidenceFusion | None = None,
        policy: DecisionPolicy | None = None,
        selector: ActionSelector | None = None,
        reasoner: Reasoner | Any | None = None,
        verifier: Verifier | Any | None = None,
        memory: StateMemory | None = None,
        config: Mapping[str, Any] | None = None,
    ):
        cfg = dict(config or {})
        self.fusion = fusion or EvidenceFusion(cfg.get("fusion_weights"))
        self.policy = policy or DecisionPolicy(cfg.get("decision_policy"))
        self.selector = selector or ActionSelector(cfg.get("action_selection"))
        self.reasoner = reasoner
        self.verifier = verifier
        self.memory = memory or StateMemory(max_records=int(cfg.get("memory_max_records", 10000)))

    def _with_memory(self, state: CollectiveState) -> CollectiveState:
        recent = self.memory.recent(limit=5, before_window_id=state.window_id)
        history = dict(state.history_state)
        history["controller_recent_outcomes"] = recent
        history["controller_action_statistics"] = self.memory.action_statistics()
        return replace(state, history_state=history)

    @staticmethod
    def _call_reasoner(reasoner: Any, state: CollectiveState, candidates: list[ActionCandidate]) -> Any:
        if hasattr(reasoner, "select_action"):
            return reasoner.select_action(state, candidates)
        if callable(reasoner):
            return reasoner(state, candidates)
        raise TypeError("reasoner must be callable or expose select_action(state, candidates)")

    @staticmethod
    def _resolve_candidate(raw: Any, candidates: list[ActionCandidate]) -> ActionCandidate:
        if isinstance(raw, ActionCandidate):
            candidate_id = raw.candidate_id
        elif isinstance(raw, str):
            candidate_id = raw
        elif isinstance(raw, Mapping):
            candidate_id = raw.get("candidate_id")
            if candidate_id is None:
                action = raw.get("action")
                # Only permit an action-only selection when exactly one candidate
                # uses that action. This avoids silently accepting invented params.
                matches = [c for c in candidates if c.action == action]
                if len(matches) != 1:
                    raise ValueError("reasoner must return candidate_id when action is ambiguous")
                return matches[0]
        else:
            raise TypeError("reasoner result must be candidate_id, ActionCandidate or mapping")
        matches = [c for c in candidates if c.candidate_id == candidate_id]
        if len(matches) != 1:
            raise ValueError(f"reasoner selected a non-admissible candidate: {candidate_id!r}")
        return matches[0]

    @staticmethod
    def _call_verifier(verifier: Any, state: CollectiveState, candidate: ActionCandidate) -> Mapping[str, Any]:
        if hasattr(verifier, "verify_action"):
            result = verifier.verify_action(state, candidate)
        elif callable(verifier):
            result = verifier(state, candidate)
        else:
            raise TypeError("verifier must be callable or expose verify_action(state, candidate)")
        if not isinstance(result, Mapping):
            raise TypeError("counterfactual verifier must return a mapping")
        return dict(result)

    def process(self, incoming_state: CollectiveState) -> ControllerResult:
        state = self._with_memory(incoming_state)
        fusion_result = self.fusion.combine(state.detector_evidence, window_id=state.window_id)
        state = state.with_fusion(fusion_result)
        policy_decision = self.policy.decide(state)
        candidates = self.selector.generate(state, policy_decision)
        candidate_dicts = tuple(c.to_dict() for c in candidates)

        if policy_decision.decision in {NO_ACTION, DEFER}:
            result = ControllerResult(
                window_id=state.window_id,
                policy_decision=policy_decision.to_dict(),
                final_decision=policy_decision.decision,
                status="policy_gate_completed",
                candidates=candidate_dicts,
                notes=("No mitigation action was executed.",),
            )
            self._record_result(result)
            return result

        if self.reasoner is None:
            result = ControllerResult(
                window_id=state.window_id,
                policy_decision=policy_decision.to_dict(),
                final_decision=DEFER,
                status="reasoner_not_configured_candidates_only",
                candidates=candidate_dicts,
                notes=("Policy gate passed; candidates are returned for audit but none is selected.",),
            )
            self._record_result(result)
            return result

        try:
            raw_choice = self._call_reasoner(self.reasoner, state, candidates)
            selected = self._resolve_candidate(raw_choice, candidates)
            if isinstance(raw_choice, Mapping) and raw_choice.get("rationale"):
                # Preserve the local reasoner's rationale while retaining the
                # exact, pre-approved action/target/parameter tuple.
                selected = replace(selected, reason=str(raw_choice["rationale"])[:500])
        except (TypeError, ValueError) as exc:
            result = ControllerResult(
                window_id=state.window_id,
                policy_decision=policy_decision.to_dict(),
                final_decision=DEFER,
                status="reasoner_output_rejected",
                candidates=candidate_dicts,
                notes=(str(exc), "No action was executed."),
            )
            self._record_result(result)
            return result

        if selected.action == "NO_ACTION":
            requested_outcome = selected.parameters.get("controller_outcome")
            deferred = requested_outcome == DEFER
            result = ControllerResult(
                window_id=state.window_id,
                policy_decision=policy_decision.to_dict(),
                final_decision=DEFER if deferred else NO_ACTION,
                status="candidate_target_or_evidence_deferred" if deferred else "reasoner_abstained",
                candidates=candidate_dicts,
                selected_action=selected.to_dict(),
                notes=(("No additional evidence is acquired; controller defers because the proposal is not grounded.",) if deferred else ("Reasoner selected the explicit NO_ACTION candidate.",)),
            )
            self._record_result(result)
            return result

        if self.verifier is None:
            result = ControllerResult(
                window_id=state.window_id,
                policy_decision=policy_decision.to_dict(),
                final_decision=DEFER,
                status="counterfactual_verifier_not_configured",
                candidates=candidate_dicts,
                selected_action=selected.to_dict(),
                notes=("Action is proposed but unverified; no action was executed.",),
            )
            self._record_result(result)
            return result

        try:
            cf = dict(self._call_verifier(self.verifier, state, selected))
            cf.setdefault("acceptance_basis", "verifier_defined_counterfactual_criterion")
            cf.setdefault("interpretation", "counterfactual criterion only; not proof of anomaly correctness or real-world benefit")
            # The controller passes no labels to the verifier. Custom verifier
            # implementations must preserve that separation themselves.
            cf.setdefault("ground_truth_used_for_acceptance", False)
            cf.setdefault("execution_performed", False)
            if cf.get("cf_evaluated") is not True or not isinstance(cf.get("accepted"), bool):
                # Never propagate legacy accepted=True for a skipped CF as if
                # the score/cost criterion had been evaluated.
                cf["accepted"] = None
        except Exception as exc:
            result = ControllerResult(
                window_id=state.window_id,
                policy_decision=policy_decision.to_dict(),
                final_decision=DEFER,
                status="counterfactual_verification_error",
                candidates=candidate_dicts,
                selected_action=selected.to_dict(),
                notes=(f"{type(exc).__name__}: {exc}", "No action was executed."),
            )
            self._record_result(result)
            return result

        cf_evaluated = cf.get("cf_evaluated") is True
        cf_accepted = cf.get("accepted") if cf_evaluated and isinstance(cf.get("accepted"), bool) else None
        if cf_evaluated and cf_accepted is True:
            final_decision, status = MITIGATE_PROPOSED, "counterfactual_accepted_not_executed"
        elif cf_evaluated and cf_accepted is False:
            final_decision, status = NO_ACTION, "counterfactual_rejected"
        else:
            final_decision, status = DEFER, "counterfactual_result_inconclusive"

        result = ControllerResult(
            window_id=state.window_id,
            policy_decision=policy_decision.to_dict(),
            final_decision=final_decision,
            status=status,
            candidates=candidate_dicts,
            selected_action=selected.to_dict(),
            counterfactual=cf,
            execution_performed=False,
            notes=("Counterfactual acceptance, when present, reflects only the configured graph-copy score-reduction/cost criterion; it does not establish anomaly correctness or real-world benefit. No action was executed.",),
        )
        self._record_result(result)
        return result

    def _record_result(self, result: ControllerResult) -> None:
        selected = result.selected_action or {}
        cf = result.counterfactual or {}
        memory_record = {
            "window_id": result.window_id,
            "policy_decision": result.policy_decision.get("decision"),
            "final_decision": result.final_decision,
            "status": result.status,
            "action": selected.get("action"),
            "accepted": cf.get("accepted") if cf.get("cf_evaluated") is True and isinstance(cf.get("accepted"), bool) else None,
            "reduction_ratio": cf.get("reduction_ratio"),
            "mitigation_score": cf.get("mitigation_score"),
            "intervention_cost": cf.get("intervention_cost"),
            "execution_performed": False,
            "counterfactual_only": bool(cf),
        }
        self.memory.record(memory_record)

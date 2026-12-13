"""Constrained candidate-action generation for the research controller.

The module proposes candidates only. It never mutates a graph, executes an
action, or allows a reasoner to invent a new action type/parameter set.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Mapping, Sequence

from app.agent.action_schema import VALID_ACTION_TYPES
from app.research.decision_policy import MITIGATE, NO_ACTION, DEFER, PolicyDecision
from app.research.state import CollectiveState


DEFAULT_ACTION_CATALOG: tuple[dict[str, Any], ...] = (
    {"action": "EDGE_DOWNWEIGHTING", "parameters": {"factor": 0.5}},
    {"action": "EDGE_PRUNING", "parameters": {"max_edges": 50}},
    {"action": "NODE_ACTIVITY_THROTTLING", "parameters": {"max_out_edges": 5}},
    {"action": "SUBGRAPH_ISOLATION_SIMULATION", "parameters": {"community_id": -1}},
)


@dataclass(frozen=True)
class ActionCandidate:
    candidate_id: str
    action: str
    targets: tuple[str, ...]
    parameters: Mapping[str, Any]
    reason: str
    estimated_cost: float | None = None

    def __post_init__(self) -> None:
        if self.action not in VALID_ACTION_TYPES:
            raise ValueError(f"unsupported action: {self.action}")
        if self.estimated_cost is not None and self.estimated_cost < 0:
            raise ValueError("estimated_cost must be non-negative")
        if self.action == "NO_ACTION" and self.targets:
            raise ValueError("NO_ACTION candidate must not have targets")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["targets"] = list(self.targets)
        payload["parameters"] = dict(self.parameters)
        return payload


class ActionSelector:
    def __init__(self, config: Mapping[str, Any] | None = None):
        cfg = dict(config or {})
        self.max_targets = max(1, int(cfg.get("max_targets", 10)))
        self.catalog = tuple(cfg.get("catalog", DEFAULT_ACTION_CATALOG))

    @staticmethod
    def _targets(state: CollectiveState) -> tuple[str, ...]:
        raw = state.mitigation_context.get("target_candidates", [])
        if not isinstance(raw, (list, tuple)):
            return ()
        # Stable order and string normalization are important for reproducibility.
        return tuple(dict.fromkeys(str(x) for x in raw if x is not None))

    def generate(self, state: CollectiveState, decision: PolicyDecision) -> list[ActionCandidate]:
        """Generate only admissible choices consistent with the policy decision."""
        if decision.window_id != state.window_id:
            raise ValueError("policy decision and state window IDs do not match")
        no_action = ActionCandidate(
            candidate_id=f"w{state.window_id}:NO_ACTION",
            action=NO_ACTION,
            targets=(),
            parameters={},
            reason="safe abstention candidate",
            estimated_cost=0.0,
        )
        if decision.decision == NO_ACTION:
            return [no_action]
        if decision.decision == DEFER:
            return [ActionCandidate(
                candidate_id=f"w{state.window_id}:DEFER",
                action=NO_ACTION,
                targets=(),
                parameters={"controller_outcome": DEFER},
                reason="deferred due to insufficient or conflicting evidence; no evidence acquisition is performed",
                estimated_cost=0.0,
            )]
        if decision.decision != MITIGATE:
            raise ValueError(f"unsupported policy decision: {decision.decision}")

        targets = self._targets(state)[:self.max_targets]
        if not targets:
            return [ActionCandidate(
                candidate_id=f"w{state.window_id}:DEFER",
                action=NO_ACTION,
                targets=(),
                parameters={"controller_outcome": DEFER},
                reason="deferred because no grounded target candidates are available",
                estimated_cost=0.0,
            )]

        configured = state.mitigation_context.get("admissible_actions")
        catalog: Sequence[Mapping[str, Any]] = configured if isinstance(configured, list) else self.catalog
        out = [no_action]
        seen: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        for raw in catalog:
            if not isinstance(raw, Mapping):
                continue
            action = str(raw.get("action", ""))
            if action not in VALID_ACTION_TYPES or action == NO_ACTION:
                continue
            params = dict(raw.get("parameters") or {})
            # Stable signature avoids duplicate action/parameter candidates.
            signature = (action, tuple(sorted((str(k), repr(v)) for k, v in params.items())))
            if signature in seen:
                continue
            seen.add(signature)
            candidate_targets = tuple(str(x) for x in raw.get("targets", targets))
            if not candidate_targets:
                continue
            out.append(ActionCandidate(
                candidate_id=f"w{state.window_id}:{action}:{len(out)}",
                action=action,
                targets=candidate_targets[:self.max_targets],
                parameters=params,
                reason="admissible research candidate; effect must be counterfactually verified",
                estimated_cost=(float(raw["estimated_cost"]) if raw.get("estimated_cost") is not None else None),
            ))
        return out

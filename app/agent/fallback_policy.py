"""
Fallback Policy
===============
Deterministic rule-based decision when the LLM is unavailable.

The rules are intentionally simple and interpretable so that the pipeline
never depends on an external service.
"""

from __future__ import annotations

from typing import Any

from app.agent.action_schema import ActionDecision
from app.risk.risk_assessor import RiskAssessment
from app.anomaly.event import AnomalyEvent


def decide_fallback(
    event: AnomalyEvent,
    risk: RiskAssessment,
    node_deltas: dict[str, list[dict[str, Any]]] | None = None,
) -> ActionDecision:
    """
    Simple, deterministic policy.

    Rules:
        - risk = low                 -> NO_ACTION
        - risk = medium              -> EDGE_DOWNWEIGHTING on top-3 nodes
        - risk = high, single node   -> NODE_ACTIVITY_THROTTLING on that node
        - risk = high, multi node    -> EDGE_PRUNING on top-5 nodes
        - risk = critical            -> SUBGRAPH_ISOLATION_SIMULATION
    """
    node_deltas = node_deltas or {}

    # Pick the top-degree-increasing nodes as prime suspects
    top_nodes = [d["node"] for d in node_deltas.get("top_degree_increase", [])]
    top_nodes = top_nodes[:10]

    if risk.risk_level == "low":
        return ActionDecision(
            window_id=event.window_id,
            action="NO_ACTION",
            targets=[],
            parameters={},
            reason=f"Low risk ({risk.risk_score:.2f}); monitoring only.",
            confidence=0.6,
            source="fallback",
        )

    if risk.risk_level == "medium":
        return ActionDecision(
            window_id=event.window_id,
            action="EDGE_DOWNWEIGHTING",
            targets=top_nodes[:3],
            parameters={"factor": 0.5},
            reason=f"Medium risk ({risk.risk_score:.2f}); downweight top-3 nodes' edges.",
            confidence=0.55,
            source="fallback",
        )

    if risk.risk_level == "high":
        if len(top_nodes) <= 1:
            return ActionDecision(
                window_id=event.window_id,
                action="NODE_ACTIVITY_THROTTLING",
                targets=top_nodes,
                parameters={"max_out_edges": 5},
                reason=f"High risk ({risk.risk_score:.2f}); single dominant node.",
                confidence=0.6,
                source="fallback",
            )
        return ActionDecision(
            window_id=event.window_id,
            action="EDGE_PRUNING",
            targets=top_nodes[:5],
            parameters={"max_edges": 50},
            reason=f"High risk ({risk.risk_score:.2f}); prune top-5 suspicious edges.",
            confidence=0.65,
            source="fallback",
        )

    # critical
    return ActionDecision(
        window_id=event.window_id,
        action="SUBGRAPH_ISOLATION_SIMULATION",
        targets=top_nodes[:10],
        parameters={"community_id": -1},
        reason=f"Critical risk ({risk.risk_score:.2f}); isolate suspected subgraph.",
        confidence=0.7,
        source="fallback",
    )
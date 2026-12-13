"""
Safe Action Catalog
===================
The COMPLETE set of actions the AI agent is allowed to select.
Nothing outside this catalog can be executed.

Every action is a SIMULATION. No real user is banned, no message is sent,
no external platform is modified.
"""

from __future__ import annotations

from typing import Any


ACTION_CATALOG: dict[str, dict[str, Any]] = {
    "NO_ACTION": {
        "description": (
            "Take no action. Use when the anomaly is low-risk, likely "
            "explained by a legitimate event, or would benefit from observation."
        ),
        "parameters": {},
    },
    "EDGE_PRUNING": {
        "description": (
            "Simulate removal of specific edges from the graph. Used when a "
            "small set of edges is driving the anomaly (e.g. sudden burst of "
            "activity between the same pair or cluster)."
        ),
        "parameters": {
            "max_edges": "int (default 50) — hard cap on removed edges",
        },
    },
    "EDGE_DOWNWEIGHTING": {
        "description": (
            "Simulate reducing the weight of specific edges instead of removing "
            "them. Use when the edges are suspicious but not clearly malicious."
        ),
        "parameters": {
            "factor": "float in (0,1) — multiplier applied to weights",
        },
    },
    "NODE_ACTIVITY_THROTTLING": {
        "description": (
            "Simulate reducing the activity of specific nodes (e.g. cap their "
            "outgoing edges). Use when a single node drives the anomaly."
        ),
        "parameters": {
            "max_out_edges": "int — cap on outgoing edges per target node",
        },
    },
    "SUBGRAPH_ISOLATION_SIMULATION": {
        "description": (
            "Simulate isolating a small subgraph (e.g. a suspicious community) "
            "by removing its cross-boundary edges. Use when an entire community "
            "appears to be coordinating an anomaly."
        ),
        "parameters": {
            "community_id": "int — community index from SNA",
        },
    },
}


def list_action_types() -> list[str]:
    return list(ACTION_CATALOG.keys())


def get_action_spec(action: str) -> dict[str, Any] | None:
    return ACTION_CATALOG.get(action)
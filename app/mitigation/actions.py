"""
Action Handlers
===============
Each handler applies ONE catalog action to a COPY of the graph.
The original graph is never modified.

All handlers return:
    (modified_graph, modifications_summary)
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Any
import networkx as nx

from app.agent.action_schema import ActionDecision


class BaseAction(ABC):
    name: str = "BASE"

    @abstractmethod
    def apply(self, G: nx.DiGraph, decision: ActionDecision) -> tuple[nx.DiGraph, dict[str, Any]]:
        raise NotImplementedError


# ------------------------------------------------------------------
class NoAction(BaseAction):
    name = "NO_ACTION"

    def apply(self, G, decision):
        return G.copy(), {"edges_modified": 0, "edges_removed": 0, "type": self.name}


# ------------------------------------------------------------------
class EdgePruningAction(BaseAction):
    name = "EDGE_PRUNING"

    def apply(self, G, decision):
        H = G.copy()
        max_edges = int(decision.parameters.get("max_edges", 50))
        targets = set(decision.targets)

        # Candidate edges: any edge touching a target node
        candidates = []
        for u, v, d in H.edges(data=True):
            if u in targets or v in targets:
                candidates.append((d.get("weight", 1.0), u, v))

        # Remove heaviest first
        candidates.sort(reverse=True)
        removed = 0
        for _, u, v in candidates:
            if removed >= max_edges:
                break
            if H.has_edge(u, v):
                H.remove_edge(u, v)
                removed += 1

        return H, {
            "type": self.name,
            "edges_removed": removed,
            "edges_modified": removed,
            "targets": sorted(targets),
        }


# ------------------------------------------------------------------
class EdgeDownweightingAction(BaseAction):
    name = "EDGE_DOWNWEIGHTING"

    def apply(self, G, decision):
        H = G.copy()
        factor = float(decision.parameters.get("factor", 0.5))
        factor = max(0.0, min(1.0, factor))
        targets = set(decision.targets)

        modified = 0
        for u, v, d in H.edges(data=True):
            if u in targets or v in targets:
                old_w = d.get("weight", 1.0)
                d["weight"] = old_w * factor
                if old_w > 0 and abs(old_w - d["weight"]) > 1e-12:
                    modified += 1

        return H, {
            "type": self.name,
            "edges_modified": modified,
            "edges_removed": 0,
            "factor": factor,
            "targets": sorted(targets),
        }


# ------------------------------------------------------------------
class NodeActivityThrottlingAction(BaseAction):
    name = "NODE_ACTIVITY_THROTTLING"

    def apply(self, G, decision):
        H = G.copy()
        max_out = int(decision.parameters.get("max_out_edges", 5))
        targets = list(decision.targets)

        removed = 0
        for node in targets:
            if node not in H:
                continue
            out_edges = list(H.out_edges(node, data=True))
            out_edges.sort(key=lambda x: x[2].get("weight", 1.0), reverse=True)
            for u, v, _ in out_edges[max_out:]:
                if H.has_edge(u, v):
                    H.remove_edge(u, v)
                    removed += 1

        return H, {
            "type": self.name,
            "edges_removed": removed,
            "edges_modified": removed,
            "max_out_edges": max_out,
            "targets": targets,
        }


# ------------------------------------------------------------------
class SubgraphIsolationAction(BaseAction):
    name = "SUBGRAPH_ISOLATION_SIMULATION"

    def apply(self, G, decision):
        H = G.copy()
        community_id = decision.parameters.get("community_id", -1)
        targets = set(decision.targets)

        # If community_id < 0, fall back to using targets as a proxy community
        if community_id is None or int(community_id) < 0:
            if not targets:
                return H, {
                    "type": self.name,
                    "edges_removed": 0,
                    "edges_modified": 0,
                    "reason": "no_targets_no_community",
                }
            community_nodes = targets
        else:
            community_nodes = targets  # we don't have community map here; caller may pass it

        removed = 0
        for u, v in list(H.edges()):
            in_u = u in community_nodes
            in_v = v in community_nodes
            # remove cross-boundary edges only
            if in_u != in_v:
                H.remove_edge(u, v)
                removed += 1

        return H, {
            "type": self.name,
            "edges_removed": removed,
            "edges_modified": removed,
            "community_size": len(community_nodes),
        }


# ------------------------------------------------------------------
ACTION_REGISTRY: dict[str, BaseAction] = {
    "NO_ACTION": NoAction(),
    "EDGE_PRUNING": EdgePruningAction(),
    "EDGE_DOWNWEIGHTING": EdgeDownweightingAction(),
    "NODE_ACTIVITY_THROTTLING": NodeActivityThrottlingAction(),
    "SUBGRAPH_ISOLATION_SIMULATION": SubgraphIsolationAction(),
}


def apply_action(
    G: nx.DiGraph, decision: ActionDecision
) -> tuple[nx.DiGraph, dict[str, Any]]:
    handler = ACTION_REGISTRY.get(decision.action)
    if handler is None:
        # Unknown action -> no-op, log via modifications
        H = G.copy()
        return H, {"type": "UNKNOWN", "edges_modified": 0, "edges_removed": 0,
                   "reason": f"unknown_action:{decision.action}"}
    return handler.apply(G, decision)
"""Safe graph-copy mitigation actions and a deterministic graduated policy."""
from __future__ import annotations
import networkx as nx


def quarantine_nodes(G: nx.DiGraph, nodes, *, mode: str = "soft"):
    """Soft quarantine retains nodes but marks them; hard mode removes incident edges.

    Soft quarantine is a simulation annotation, not enforcement on an external platform.
    """
    if mode not in {"soft", "hard"}: raise ValueError("mode must be soft or hard")
    H = G.copy(); selected = {n for n in nodes if n in H}; removed = 0
    for node in selected:
        H.nodes[node]["quarantined"] = True
        H.nodes[node]["quarantine_mode"] = mode
    if mode == "hard":
        for u, v in list(H.edges()):
            if u in selected or v in selected:
                H.remove_edge(u, v); removed += 1
    return H, {"action": "NODE_QUARANTINE", "mode": mode, "nodes_marked": len(selected), "edges_removed": removed, "simulation_only": True}


def community_rate_limit(G: nx.DiGraph, community_nodes, *, max_out_edges: int = 5):
    H = G.copy(); members = set(community_nodes); removed = 0
    if max_out_edges < 0: raise ValueError("max_out_edges must be >= 0")
    for node in sorted(members, key=repr):
        if node not in H: continue
        edges = sorted(H.out_edges(node, data=True), key=lambda e: (-float(e[2].get("weight", 1.0)), repr(e[1])))
        for u, v, _ in edges[max_out_edges:]:
            if H.has_edge(u, v): H.remove_edge(u, v); removed += 1
    return H, {"action": "COMMUNITY_RATE_LIMIT", "community_size": len(members), "max_out_edges": max_out_edges, "edges_removed": removed, "simulation_only": True}


def truncate_cascade(G: nx.DiGraph, seed_nodes, *, max_depth: int = 2, max_children: int = 5):
    """Keep only the earliest/strongest bounded propagation tree from seed nodes."""
    if max_depth < 0 or max_children < 0: raise ValueError("depth/children must be non-negative")
    H = G.copy(); seeds = [n for n in seed_nodes if n in H]; allowed = set(seeds); frontier = list(seeds)
    for _ in range(max_depth):
        nxt = []
        for node in frontier:
            children = sorted(H.successors(node), key=lambda v: (-float(H[node][v].get("weight", 1.0)), repr(v)))[:max_children]
            for child in children:
                if child not in allowed: allowed.add(child); nxt.append(child)
        frontier = nxt
    removed = 0
    for u, v in list(H.edges()):
        if u in allowed and v not in allowed:
            H.remove_edge(u, v); removed += 1
    return H, {"action": "CASCADE_TRUNCATION", "allowed_nodes": len(allowed), "max_depth": max_depth, "max_children": max_children, "edges_removed": removed, "simulation_only": True}


def graduated_response(risk_level: str, confidence: float, *, human_approval_required: bool = True) -> dict:
    """Map calibrated risk/confidence to a response tier; never executes actions."""
    risk = str(risk_level).lower(); conf = max(0.0, min(1.0, float(confidence)))
    if risk not in {"low", "medium", "high", "critical"}: raise ValueError("unknown risk level")
    if risk == "low" or conf < 0.35: action = "NO_ACTION"
    elif risk == "medium" or conf < 0.60: action = "NODE_ACTIVITY_THROTTLING"
    elif risk == "high" or conf < 0.80: action = "NODE_QUARANTINE_SOFT"
    else: action = "NODE_QUARANTINE_HARD"
    return {"action": action, "risk_level": risk, "confidence": conf,
            "requires_human_approval": bool(human_approval_required),
            "executed": False, "policy_version": "graduated_response_v1"}

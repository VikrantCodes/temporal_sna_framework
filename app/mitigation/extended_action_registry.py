"""Opt-in advanced graph-copy actions; the frozen core action registry is untouched."""
from __future__ import annotations
from app.mitigation.actions import apply_action as apply_core_action
from app.mitigation.advanced_actions import quarantine_nodes, community_rate_limit, truncate_cascade

EXTENDED_ACTIONS={"NODE_QUARANTINE_SOFT","NODE_QUARANTINE_HARD","COMMUNITY_RATE_LIMIT","CASCADE_TRUNCATION"}

def apply_extended_action(G, decision):
    action=str(getattr(decision,"action","NO_ACTION"))
    params=dict(getattr(decision,"parameters",{}) or {})
    targets=list(getattr(decision,"targets",[]) or [])
    if action=="NODE_QUARANTINE_SOFT": return quarantine_nodes(G,targets,mode="soft")
    if action=="NODE_QUARANTINE_HARD": return quarantine_nodes(G,targets,mode="hard")
    if action=="COMMUNITY_RATE_LIMIT": return community_rate_limit(G,targets,max_out_edges=int(params.get("max_out_edges",5)))
    if action=="CASCADE_TRUNCATION": return truncate_cascade(G,targets,max_depth=int(params.get("max_depth",2)),max_children=int(params.get("max_children",5)))
    return apply_core_action(G,decision)

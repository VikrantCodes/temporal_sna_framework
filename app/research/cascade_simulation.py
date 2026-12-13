"""Monte-Carlo diffusion simulator for graph-copy cascade-mitigation sensitivity.

This is an assumption-driven independent-cascade model. It is not a calibrated
social propagation model and cannot establish real-world intervention effects.
"""
from __future__ import annotations
import math
from typing import Any, Iterable
import numpy as np
import networkx as nx
from app.mitigation.advanced_actions import truncate_cascade, quarantine_nodes, community_rate_limit


def _propagation_probabilities(G: nx.DiGraph, default_probability: float) -> dict[tuple[Any,Any], float]:
    if not 0 <= default_probability <= 1: raise ValueError("default_probability must be in [0,1]")
    out={}
    for u,v,data in G.edges(data=True):
        raw=data.get("activation_probability",data.get("probability",default_probability))
        p=float(raw)
        if not math.isfinite(p) or p<0 or p>1: raise ValueError(f"edge ({u!r},{v!r}) probability must be in [0,1]")
        out[(u,v)]=p
    return out


def simulate_independent_cascade(G: nx.DiGraph, seed_nodes: Iterable[Any], *, trials: int = 1000, default_probability: float = 0.1, seed: int = 42, max_steps: int | None = None) -> dict[str, Any]:
    if trials < 1: raise ValueError("trials must be >= 1")
    graph=G if G.is_directed() else G.to_directed()
    seeds={x for x in seed_nodes if x in graph}
    if not seeds: return {"status":"blocked_no_seed_nodes_in_graph","trials":0,"mean_spread":None,"std_spread":None,"p95_spread":None,"seed_node_count":0}
    probs=_propagation_probabilities(graph,default_probability); rng=np.random.default_rng(seed)
    step_limit=max_steps if max_steps is not None else max(1,graph.number_of_nodes())
    spreads=[]
    for _ in range(int(trials)):
        active=set(seeds); frontier=set(seeds); steps=0
        while frontier and steps<step_limit:
            new=set()
            for u in frontier:
                for v in graph.successors(u):
                    if v in active: continue
                    if rng.random() < probs.get((u,v),default_probability): new.add(v)
            new-=active
            active.update(new); frontier=new; steps+=1
        spreads.append(len(active))
    arr=np.asarray(spreads,dtype=float)
    return {"status":"complete_simulation_only","trials":int(trials),"seed":int(seed),"seed_node_count":len(seeds),"mean_spread":float(arr.mean()),"std_spread":float(arr.std(ddof=1)) if len(arr)>1 else 0.0,"median_spread":float(np.median(arr)),"p95_spread":float(np.quantile(arr,.95)),"min_spread":int(arr.min()),"max_spread":int(arr.max()),"graph_nodes":int(graph.number_of_nodes()),"graph_edges":int(graph.number_of_edges()),"default_activation_probability":float(default_probability),"probability_source":"edge activation_probability/probability attribute if present, otherwise caller-specified default","causal_claim":False,"real_outcome_data_used":False}


def compare_cascade_actions(G: nx.DiGraph, seed_nodes: Iterable[Any], *, trials: int = 1000, default_probability: float = .1, seed: int = 42, max_depth: int = 2, max_children: int = 5, quarantine_mode: str = "hard", rate_limit_max_out: int = 5) -> dict[str, Any]:
    seeds=[x for x in seed_nodes if x in G]
    baseline=simulate_independent_cascade(G,seeds,trials=trials,default_probability=default_probability,seed=seed)
    if baseline.get("status")!="complete_simulation_only":
        return {"status":"blocked_no_valid_baseline", "baseline":baseline,"scenarios":[]}
    scenarios=[]
    for name,copy_graph,details in [
        ("CASCADE_TRUNCATION",*truncate_cascade(G,seeds,max_depth=max_depth,max_children=max_children)),
        ("NODE_QUARANTINE",*quarantine_nodes(G,seeds,mode=quarantine_mode)),
        ("COMMUNITY_RATE_LIMIT",*community_rate_limit(G,seeds,max_out_edges=rate_limit_max_out)),
    ]:
        value=simulate_independent_cascade(copy_graph,seeds,trials=trials,default_probability=default_probability,seed=seed)
        delta=None; reduction=None
        if value.get("mean_spread") is not None:
            delta=float(value["mean_spread"]-baseline["mean_spread"])
            reduction=float((baseline["mean_spread"]-value["mean_spread"])/baseline["mean_spread"]) if baseline["mean_spread"]>0 else None
        scenarios.append({"action":name,"action_details":details,"simulation":value,"mean_spread_delta_vs_no_action":delta,"simulated_spread_reduction_fraction":reduction,"simulated_outcome_not_observed":True})
    return {"status":"complete_simulation_only","model":"independent_cascade_monte_carlo","baseline_no_action":baseline,"scenarios":scenarios,"same_random_seed_for_each_scenario":True,"real_outcome_data_used":False,"interpretation":"Sensitivity experiment under stated activation probabilities only. It must not be reported as observed causal or real-world mitigation effectiveness."}

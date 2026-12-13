from __future__ import annotations
import math
from collections import defaultdict
from typing import Iterable
import networkx as nx
from .types import SocialEvent
from .sentiment import summarize_sentiment

COMM_TYPES = {"reply", "message", "mention", "comment", "email", "communication", "interaction"}

def _safe_pagerank(g: nx.DiGraph, *, weight: str = "weight") -> tuple[dict, str]:
    """Compute PageRank robustly; never silently substitute a different centrality measure."""
    if not g.number_of_nodes():
        return {}, "empty_graph"
    if not g.number_of_edges():
        return {node: 1.0 / g.number_of_nodes() for node in g.nodes()}, "uniform_edgeless_graph"
    attempts = ((500, 1e-6), (2000, 1e-5), (5000, 1e-4))
    last_error = None
    for max_iter, tol in attempts:
        try:
            values = nx.pagerank(g, weight=weight, max_iter=max_iter, tol=tol)
            if all(math.isfinite(float(v)) for v in values.values()):
                return values, f"converged_max_iter_{max_iter}_tol_{tol:g}"
        except (nx.PowerIterationFailedConvergence, ZeroDivisionError, ValueError) as exc:
            last_error = exc
    # Explicitly expose unavailable PageRank instead of replacing it with degree centrality.
    return {}, f"unavailable:{type(last_error).__name__ if last_error else 'non_finite_result'}"

def gini(values: Iterable[float]) -> float | None:
    xs = [max(0.0, float(x)) for x in values if x is not None and math.isfinite(float(x))]
    if not xs: return None
    if len(xs) == 1 or sum(xs) == 0: return 0.0
    xs.sort(); n=len(xs); total=sum(xs)
    return sum((2*i-n-1)*x for i,x in enumerate(xs, start=1))/(n*total)

def _graph(events: list[SocialEvent], communication_only: bool = False) -> nx.DiGraph:
    g=nx.DiGraph()
    for e in events:
        g.add_node(e.source_node)
        if e.target_node:
            if communication_only and e.event_type.lower() not in COMM_TYPES: continue
            if g.has_edge(e.source_node,e.target_node): g[e.source_node][e.target_node]["weight"] += 1.0
            else: g.add_edge(e.source_node,e.target_node,weight=1.0)
    return g

def graph_metrics(events: list[SocialEvent], *, cumulative_nodes: int | None = None, cumulative_edges: int | None = None) -> dict:
    g=_graph(events,False)
    cg=_graph(events,True)
    n,e=g.number_of_nodes(),g.number_of_edges()
    cn,ce=cg.number_of_nodes(),cg.number_of_edges()
    if n:
        pagerank, pagerank_status = _safe_pagerank(g, weight="weight")
        pg=gini(pagerank.values()) if pagerank else None
        und=g.to_undirected()
        try: clustering=float(nx.average_clustering(und)) if n>=3 else 0.0
        except Exception: clustering=None
        if und.number_of_edges() and n>=3:
            try:
                if hasattr(nx.community,"louvain_communities"):
                    communities=list(nx.community.louvain_communities(und,seed=0,weight="weight"))
                else: communities=list(nx.community.greedy_modularity_communities(und,weight="weight"))
                modularity=float(nx.community.modularity(und,communities,weight="weight")) if len(communities)>1 else 0.0
            except Exception:
                communities=[]; modularity=None
        else: communities=[{x} for x in und.nodes()]; modularity=0.0
    else:
        pagerank={}; pg=None; clustering=None; communities=[]; modularity=None; pagerank_status="empty_graph"
    reciprocity=nx.reciprocity(cg) if cg.number_of_edges() else None
    cnodes, cedges= cg.number_of_nodes(),cg.number_of_edges()
    cent_out=sorted(cg.out_degree(),key=lambda x:(-x[1],str(x[0])))
    comm_pagerank, comm_pagerank_status = _safe_pagerank(cg, weight="weight")
    c_out=dict(cg.out_degree())
    if cnodes:
        cund=cg.to_undirected()
        try: cclustering=float(nx.average_clustering(cund)) if cnodes>=3 else 0.0
        except Exception: cclustering=None
        if cedges and cnodes>=3:
            try:
                if hasattr(nx.community,"louvain_communities"): ccommunities=list(nx.community.louvain_communities(cund,seed=0,weight="weight"))
                else: ccommunities=list(nx.community.greedy_modularity_communities(cund,weight="weight"))
                cmodularity=float(nx.community.modularity(cund,ccommunities,weight="weight")) if len(ccommunities)>1 else 0.0
            except Exception: ccommunities=[]; cmodularity=None
        else: ccommunities=[]; cmodularity=0.0
    else: cclustering=None; cmodularity=None; ccommunities=[]
    sentiments=summarize_sentiment(e.sentiment for e in events if e.text is not None or e.sentiment is not None)
    return {
        "event_count":len(events), "active_nodes":int(n), "active_edges":int(e),
        "density":float(nx.density(g)) if n>1 else 0.0,
        "reciprocity":float(nx.reciprocity(g)) if e else None,
        "communication_reciprocity":float(reciprocity) if reciprocity is not None else None,
        "communication_edge_count":int(cedges),
        "communication_density":float(nx.density(cg)) if cnodes>1 else 0.0,
        "communication_pagerank_gini":gini(comm_pagerank.values()) if comm_pagerank else None,
        "pagerank_compute_status":pagerank_status,
        "communication_pagerank_compute_status":comm_pagerank_status,
        "communication_clustering":float(cclustering) if cclustering is not None else None,
        "communication_modularity":float(cmodularity) if cmodularity is not None else None,
        "communication_community_count":len(ccommunities),
        "pagerank_gini":float(pg) if pg is not None else None,
        "clustering":float(clustering) if clustering is not None else None,
        "modularity":float(modularity) if modularity is not None else None,
        "community_count":len(communities),
        "largest_community_size":max((len(x) for x in communities),default=0),
        "mean_out_degree":(sum(c_out.values())/len(c_out)) if c_out else 0.0,
        "max_out_degree":max(c_out.values(),default=0),
        "top_actor_ids_for_action": [x[0] for x in cent_out[:5]],
        "cumulative_nodes":cumulative_nodes if cumulative_nodes is not None else int(n),
        "cumulative_edges":cumulative_edges if cumulative_edges is not None else int(e),
        **sentiments,
    }

def paired_block_bootstrap_ci(values: list[float], *, replicates: int=1000, seed: int=1701) -> dict:
    xs=[float(x) for x in values if x is not None and math.isfinite(float(x))]
    n=len(xs)
    if n<10: return {"n":n,"mean":sum(xs)/n if n else None,"ci95_low":None,"ci95_high":None,"status":"insufficient_pairs"}
    import random
    rng=random.Random(seed+n*13); block=max(2,int(n**(1/3))); means=[]
    for _ in range(max(100,replicates)):
        samp=[]
        while len(samp)<n:
            start=rng.randrange(n)
            samp.extend(xs[(start+j)%n] for j in range(block))
        means.append(sum(samp[:n])/n)
    means.sort(); lo=means[int(0.025*(len(means)-1))]; hi=means[int(0.975*(len(means)-1))]
    return {"n":n,"mean":sum(xs)/n,"ci95_low":lo,"ci95_high":hi,"block_length":block,"bootstrap_replicates":max(100,replicates),"status":"estimated_block_bootstrap_ci"}

def core_sna_metrics(events: list[SocialEvent], *, window_id: int, start_epoch: float, end_epoch: float) -> dict:
    """Call the framework's existing SNAEngine for every society/window, returning compact aggregate fields."""
    g=_graph(events,False)
    try:
        from datetime import datetime, timezone
        from app.graph.graph_state import GraphSnapshot
        from app.sna.sna_engine import SNAEngine
        snapshot=GraphSnapshot(
            window_id=int(window_id),
            start_time=datetime.fromtimestamp(float(start_epoch),tz=timezone.utc),
            end_time=datetime.fromtimestamp(float(end_epoch),tz=timezone.utc),
            mode="window", graph=g, event_count=len(events),
        )
        cfg={"metrics":{"compute_path_length":False,"compute_betweenness":False,"compute_closeness":False,"compute_pagerank":True},
             "communities":{"seed":42,"resolution":1.0}}
        out=SNAEngine(cfg).compute(snapshot)
        network=out.network.to_dict(); communities=out.communities.to_dict(); nodes=out.nodes.to_dict()
        pr_values=list((nodes.get("pagerank") or {}).values())
        return {
            "core_sna_engine":"app.sna.SNAEngine",
            "core_density":network.get("density"), "core_avg_degree":network.get("avg_degree"),
            "core_max_degree":network.get("max_degree"), "core_num_components":network.get("num_components"),
            "core_giant_component_ratio":network.get("giant_component_ratio"),
            "core_avg_clustering":network.get("avg_clustering"), "core_transitivity":network.get("transitivity"),
            "core_modularity":communities.get("modularity"), "core_num_communities":communities.get("num_communities"),
            "core_community_size_entropy":communities.get("community_size_entropy"),
            "core_pagerank_gini":gini(pr_values), "core_sna_compute_time_ms":out.total_compute_time_ms,
            "core_sna_warnings":list(network.get("warnings") or [])+list(communities.get("warnings") or [])+list(nodes.get("warnings") or []),
        }
    except Exception as exc:
        return {"core_sna_engine":"app.sna.SNAEngine","core_sna_integration_status":"unavailable",
                "core_sna_error":f"{type(exc).__name__}: {exc}"}

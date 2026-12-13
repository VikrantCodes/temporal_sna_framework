"""Non-invasive adapter combining frozen baseline metrics with advanced sidecar metrics."""
from __future__ import annotations
import networkx as nx
from app.sna.network_metrics import compute_network_metrics
from app.sna.advanced_metrics import compute_advanced_metrics

def compute_network_metrics_extended(G: nx.Graph, config: dict | None = None) -> dict:
    """Return frozen metrics plus separately namespaced advanced metrics.

    Does not edit the frozen ``network_metrics.py`` or alter baseline semantics.
    """
    config=config or {}
    base=compute_network_metrics(G,config).to_dict()
    extra=compute_advanced_metrics(G,exact_limit=int(config.get("max_exact_structure_nodes",2500)))
    base["advanced_structure_metrics"]=extra
    return base

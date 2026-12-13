"""
Mitigation Evaluator
====================
Uses the SAME AnomalyEngine (detached) for CF scoring as the baseline.
Never mutates the live graph or the real detector state.
"""

from __future__ import annotations

import logging
from typing import Any

import networkx as nx

from app.graph.graph_state import GraphSnapshot
from app.sna.sna_engine import SNAEngine, SNAFeatures
from app.features.temporal_features import TemporalFeatureExtractor
from app.anomaly.engine import AnomalyEngine

logger = logging.getLogger(__name__)


class MitigationEvaluator:
    def __init__(
        self,
        sna_engine: SNAEngine,
        extractor: TemporalFeatureExtractor,
        anomaly_engine: AnomalyEngine,
        config: dict | None = None,
    ):
        config = config or {}
        self.sna_engine = sna_engine
        self.extractor = extractor
        self.anomaly_engine = anomaly_engine
        self.lambda_cost = float(config.get("lambda_cost", 0.5))
        self.accept_threshold = float(config.get("accept_threshold", 0.05))
        self.n_sna_computations = 0
        self.n_cf_evaluations = 0

    # ------------------------------------------------------------------
    def evaluate_graph(
        self,
        modified_graph: nx.DiGraph,
        reference_snapshot: GraphSnapshot,
        baseline_state: dict,
    ) -> dict[str, Any]:
        self.n_cf_evaluations += 1

        cf_snapshot = GraphSnapshot(
            window_id=reference_snapshot.window_id,
            start_time=reference_snapshot.start_time,
            end_time=reference_snapshot.end_time,
            mode="counterfactual",
            graph=modified_graph,
            event_count=modified_graph.number_of_edges(),
        )

        self.n_sna_computations += 1
        new_sna: SNAFeatures = self.sna_engine.compute(cf_snapshot)
        new_fv = self.extractor.evaluate_counterfactual(new_sna)

        # Evaluate using the SAME fusion used for baseline (via engine detached mode).
        cf_event = self.anomaly_engine.evaluate_with_state(new_fv, baseline_state)

        return {
            "score": float(cf_event.score),
            "is_anomaly": bool(cf_event.risk in {"high", "critical"}),
            "top_features": cf_event.top_features,
            "sna": new_sna,
            "fv": new_fv,
            "event": cf_event,
        }

    # ------------------------------------------------------------------
    def compute_mitigation_score(
        self,
        baseline_score: float,
        counterfactual_score: float,
        edges_modified: int,
        total_edges: int,
    ) -> tuple[float, float, float, float, float]:
        reduction = baseline_score - counterfactual_score

        if baseline_score <= 1e-6:
            reduction_ratio = 0.0
            reduction_pct = 0.0
        else:
            reduction_ratio = reduction / baseline_score
            reduction_pct = max(-100.0, min(100.0, reduction_ratio * 100.0))

        intervention_cost = edges_modified / max(total_edges, 1)
        mitigation_score = reduction_ratio - self.lambda_cost * intervention_cost
        return reduction, reduction_ratio, reduction_pct, intervention_cost, mitigation_score

    def should_accept(self, mitigation_score: float) -> bool:
        return mitigation_score >= self.accept_threshold

    # ------------------------------------------------------------------
    def summarise_metrics(self, sna: SNAFeatures) -> dict[str, Any]:
        return {
            "num_nodes": sna.network.num_nodes,
            "num_edges": sna.network.num_edges,
            "density": round(sna.network.density, 6),
            "avg_degree": round(sna.network.avg_degree, 4),
            "clustering": round(sna.network.avg_clustering, 4),
            "modularity": round(sna.communities.modularity, 6),
            "num_communities": sna.communities.num_communities,
            "giant_component_ratio": round(sna.network.giant_component_ratio, 4),
        }
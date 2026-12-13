"""
Temporal Feature Extractor
==========================
Converts a stream of SNAFeatures into FeatureVector objects.

Two modes:
    extract()                   - streaming mode, updates rolling state
    evaluate_counterfactual()   - evaluation mode, read-only against rolling state
"""

from __future__ import annotations

import logging
from typing import Iterator, Optional

from app.sna.sna_engine import SNAFeatures
from app.features.feature_vector import FeatureVector
from app.features.rolling_stats import RollingStats

logger = logging.getLogger(__name__)


BASE_NETWORK_FEATURES: list[str] = [
    "num_nodes",
    "num_edges",
    "density",
    "avg_degree",
    "max_degree",
    "num_components",
    "giant_component_ratio",
    "avg_clustering",
    "transitivity",
    "modularity",
    "num_communities",
    "largest_community_size",
    "community_entropy",
    "avg_edge_weight",
]

DELTA_FEATURES: list[str] = [
    "num_nodes",
    "num_edges",
    "density",
    "avg_degree",
    "max_degree",
    "num_components",
    "giant_component_ratio",
    "avg_clustering",
    "modularity",
    "num_communities",
    "largest_community_size",
    "community_entropy",
]


class TemporalFeatureExtractor:
    def __init__(self, config: dict | None = None):
        config = config or {}
        self.rolling_window = int(config.get("rolling_window", 20))
        self.top_k_nodes = int(config.get("top_k_nodes", 10))
        self.track_node_deltas = bool(config.get("track_node_deltas", True))

        self._rolling: dict[str, RollingStats] = {
            name: RollingStats(name=name, window_size=self.rolling_window)
            for name in BASE_NETWORK_FEATURES
        }

        self._prev_base: Optional[dict[str, float]] = None
        self._prev_nodes: Optional[dict[str, dict[str, float]]] = None

    # ------------------------------------------------------------------
    def _extract_base(self, sna: SNAFeatures) -> dict[str, float]:
        net = sna.network
        comm = sna.communities
        return {
            "num_nodes": float(net.num_nodes),
            "num_edges": float(net.num_edges),
            "density": float(net.density),
            "avg_degree": float(net.avg_degree),
            "max_degree": float(net.max_degree),
            "num_components": float(net.num_components),
            "giant_component_ratio": float(net.giant_component_ratio),
            "avg_clustering": float(net.avg_clustering),
            "transitivity": float(net.transitivity),
            "modularity": float(comm.modularity),
            "num_communities": float(comm.num_communities),
            "largest_community_size": float(comm.largest_community_size),
            "community_entropy": float(comm.community_size_entropy),
            "avg_edge_weight": float(net.avg_edge_weight),
        }

    def _extract_node_values(self, sna: SNAFeatures) -> dict[str, dict[str, float]]:
        nodes = sna.nodes
        all_nodes = sorted(set(nodes.degree) | set(nodes.pagerank) | set(nodes.betweenness))
        return {
            n: {
                "degree": float(nodes.degree.get(n, 0)),
                "pagerank": float(nodes.pagerank.get(n, 0.0)),
                "betweenness": float(nodes.betweenness.get(n, 0.0)),
            }
            for n in all_nodes
        }

    def _compute_node_deltas(
        self, current: dict[str, dict[str, float]]
    ) -> dict[str, list[dict]]:
        if self._prev_nodes is None:
            return {
                "top_degree_increase": [],
                "top_pagerank_increase": [],
                "top_betweenness_increase": [],
            }

        deltas: list[dict] = []
        all_nodes = sorted(set(current) | set(self._prev_nodes))
        for n in all_nodes:
            cur = current.get(n, {"degree": 0.0, "pagerank": 0.0, "betweenness": 0.0})
            prev = self._prev_nodes.get(n, {"degree": 0.0, "pagerank": 0.0, "betweenness": 0.0})
            deltas.append({
                "node": n,
                "delta_degree": cur["degree"] - prev["degree"],
                "delta_pagerank": cur["pagerank"] - prev["pagerank"],
                "delta_betweenness": cur["betweenness"] - prev["betweenness"],
            })

        def top_k(key: str) -> list[dict]:
            return sorted(deltas, key=lambda x: x[key], reverse=True)[: self.top_k_nodes]

        return {
            "top_degree_increase": top_k("delta_degree"),
            "top_pagerank_increase": top_k("delta_pagerank"),
            "top_betweenness_increase": top_k("delta_betweenness"),
        }

    def _build_scalars(self, base: dict[str, float], push: bool) -> dict[str, float]:
        scalars: dict[str, float] = {}

        for name, value in base.items():
            scalars[f"net_{name}"] = value

        if self._prev_base is not None:
            for name in DELTA_FEATURES:
                prev = self._prev_base.get(name)
                cur = base.get(name)
                scalars[f"delta_{name}"] = (
                    float(cur - prev) if prev is not None and cur is not None else 0.0
                )
        else:
            for name in DELTA_FEATURES:
                scalars[f"delta_{name}"] = 0.0

        for name in BASE_NETWORK_FEATURES:
            value = base[name]
            rs = self._rolling[name]
            mean = rs.mean()
            std = rs.std()
            z = rs.z_score(value)
            scalars[f"roll_mean_{name}"] = mean if mean is not None else value
            scalars[f"roll_std_{name}"] = std if std is not None else 0.0
            scalars[f"z_{name}"] = z if z is not None else 0.0
            if push:
                rs.push(value)

        return scalars

        # ------------------------------------------------------------------
    # State snapshot / restore (for counterfactual evaluation isolation)
    # ------------------------------------------------------------------
    def snapshot_state(self) -> dict:
        """
        Return a deep copy of the extractor's rolling state, so it can be
        restored after a detached counterfactual evaluation.
        """
        return {
            "rolling": {
                name: list(rs._history)
                for name, rs in self._rolling.items()
            },
            "prev_base": (
                dict(self._prev_base) if self._prev_base is not None else None
            ),
            "prev_nodes": (
                {n: dict(v) for n, v in self._prev_nodes.items()}
                if self._prev_nodes is not None else None
            ),
        }

    def restore_state(self, snapshot: dict) -> None:
        """
        Restore extractor state from a snapshot produced by snapshot_state().
        """
        if snapshot is None:
            return

        rolling = snapshot.get("rolling", {})
        for name, hist in rolling.items():
            if name in self._rolling:
                # Preserve the deque maxlen semantics
                self._rolling[name]._history = type(
                    self._rolling[name]._history
                )(hist, maxlen=self._rolling[name]._history.maxlen)

        prev_base = snapshot.get("prev_base")
        self._prev_base = dict(prev_base) if prev_base is not None else None

        prev_nodes = snapshot.get("prev_nodes")
        self._prev_nodes = (
            {n: dict(v) for n, v in prev_nodes.items()}
            if prev_nodes is not None else None
        )
        
    # ------------------------------------------------------------------
    # Streaming mode
    # ------------------------------------------------------------------
    def extract(self, sna: SNAFeatures) -> FeatureVector:
        base = self._extract_base(sna)
        scalars = self._build_scalars(base, push=True)

        node_values = self._extract_node_values(sna)
        node_deltas = (
            self._compute_node_deltas(node_values) if self.track_node_deltas else {}
        )

        fv = FeatureVector(
            window_id=sna.window_id,
            start_time=sna.start_time,
            end_time=sna.end_time,
            scalars=scalars,
            node_deltas=node_deltas,
            meta={
                "num_nodes": sna.num_nodes,
                "num_edges": sna.num_edges,
                "mode": sna.mode,
                "base_warnings": sna.network.warnings + sna.communities.warnings,
            },
        )

        self._prev_base = base
        self._prev_nodes = node_values
        return fv

    # ------------------------------------------------------------------
    # Evaluation mode — does NOT mutate rolling state
    # ------------------------------------------------------------------
    def evaluate_counterfactual(self, sna: SNAFeatures) -> FeatureVector:
        base = self._extract_base(sna)
        scalars = self._build_scalars(base, push=False)

        return FeatureVector(
            window_id=sna.window_id,
            start_time=sna.start_time,
            end_time=sna.end_time,
            scalars=scalars,
            node_deltas={},
            meta={
                "num_nodes": sna.num_nodes,
                "num_edges": sna.num_edges,
                "mode": sna.mode,
                "counterfactual": True,
            },
        )

    # ------------------------------------------------------------------
    def run(self, sna_stream: Iterator[SNAFeatures]) -> Iterator[FeatureVector]:
        for sna in sna_stream:
            yield self.extract(sna)
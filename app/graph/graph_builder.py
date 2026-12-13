"""
Dynamic Graph Builder
=====================
Builds temporal graphs from a stream of TimeWindow objects.

Design:
    - Maintains ONE cumulative graph, updated in place (memory efficient).
    - Creates a NEW window graph for each TimeWindow (kept in history).
    - History is a bounded deque so memory stays bounded.

Config (from settings.yaml -> graph):
    directed                 : bool  (default True)
    weighted                 : bool  (default True)
    history_size             : int   (default 24)
    keep_cumulative_history  : bool  (default False)
    track_interaction_types  : bool  (default True)
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Iterator, Optional

import networkx as nx

from app.streaming.time_window import TimeWindow
from app.graph.graph_state import GraphSnapshot

logger = logging.getLogger(__name__)


class DynamicGraphBuilder:
    """Incrementally builds cumulative + window graphs from TimeWindows."""

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.directed = bool(config.get("directed", True))
        self.weighted = bool(config.get("weighted", True))
        self.history_size = int(config.get("history_size", 24))
        self.keep_cumulative_history = bool(
            config.get("keep_cumulative_history", False)
        )
        self.track_interaction_types = bool(
            config.get("track_interaction_types", True)
        )

        # Cumulative graph persists across windows
        self._cumulative: nx.DiGraph = self._new_graph()

        # Rolling history of window graphs (and optionally cumulative snapshots)
        self._window_history: deque[GraphSnapshot] = deque(maxlen=self.history_size)
        self._cum_history: deque[GraphSnapshot] = deque(maxlen=self.history_size)

        # Stats
        self.total_events_processed = 0
        self.windows_processed = 0

    # ------------------------------------------------------------------
    def _new_graph(self) -> nx.DiGraph:
        return nx.DiGraph() if self.directed else nx.Graph()

    # ------------------------------------------------------------------
    def _apply_event(self, G: nx.DiGraph, event) -> None:
        """Apply a single event to a graph, updating nodes/edges in place."""
        src = event.source_node
        tgt = event.target_node
        ts = event.timestamp

        # --- nodes ---
        for node in (src, tgt):
            if node not in G:
                G.add_node(
                    node,
                    first_seen=ts,
                    last_seen=ts,
                    activity_count=0,
                )
            data = G.nodes[node]
            data["activity_count"] = data.get("activity_count", 0) + 1
            data["last_seen"] = ts

        # --- edge ---
        if G.has_edge(src, tgt):
            edge = G[src][tgt]
            edge["weight"] = edge.get("weight", 0.0) + float(event.weight)
            edge["last_seen"] = ts
            if self.track_interaction_types:
                types = edge.setdefault("interaction_types", {})
                types[event.interaction_type] = types.get(event.interaction_type, 0) + 1
        else:
            edge_attrs = {
                "weight": float(event.weight),
                "first_seen": ts,
                "last_seen": ts,
            }
            if self.track_interaction_types:
                edge_attrs["interaction_types"] = {event.interaction_type: 1}
            G.add_edge(src, tgt, **edge_attrs)

    # ------------------------------------------------------------------
    def build_from_window(self, window: TimeWindow) -> GraphSnapshot:
        """
        Ingest one TimeWindow and return a GraphSnapshot of the WINDOW graph.
        Also updates the cumulative graph.
        """
        # 1. Build a fresh graph for this window
        G_window = self._new_graph()

        # 2. Apply all events to BOTH window graph and cumulative graph
        for event in window.events:
            self._apply_event(G_window, event)
            self._apply_event(self._cumulative, event)

        self.total_events_processed += len(window.events)
        self.windows_processed += 1

        # 3. Package window snapshot
        snap = GraphSnapshot(
            window_id=window.window_id,
            start_time=window.start_time,
            end_time=window.end_time,
            mode="window",
            graph=G_window,
            event_count=window.event_count,
        )
        self._window_history.append(snap)

        # 4. Optionally snapshot the cumulative state
        if self.keep_cumulative_history:
            import copy
            cum_copy = copy.deepcopy(self._cumulative)
            cum_snap = GraphSnapshot(
                window_id=window.window_id,
                start_time=window.start_time,
                end_time=window.end_time,
                mode="cumulative",
                graph=cum_copy,
                event_count=self._cumulative.number_of_edges(),
            )
            self._cum_history.append(cum_snap)

        return snap

    # ------------------------------------------------------------------
    def build_from_windows(
        self, windows: Iterator[TimeWindow]
    ) -> Iterator[GraphSnapshot]:
        """Yield a GraphSnapshot per incoming TimeWindow."""
        for window in windows:
            yield self.build_from_window(window)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    def get_cumulative_graph(self) -> nx.DiGraph:
        """Return the current cumulative graph (live reference)."""
        return self._cumulative

    def get_window_history(self) -> list[GraphSnapshot]:
        """Return the recent window snapshots (oldest → newest)."""
        return list(self._window_history)

    def get_cumulative_history(self) -> list[GraphSnapshot]:
        return list(self._cum_history)

    def get_latest_window_snapshot(self) -> Optional[GraphSnapshot]:
        return self._window_history[-1] if self._window_history else None

    # ------------------------------------------------------------------
    def stats(self) -> dict:
        return {
            "windows_processed": self.windows_processed,
            "total_events_processed": self.total_events_processed,
            "cumulative_nodes": self._cumulative.number_of_nodes(),
            "cumulative_edges": self._cumulative.number_of_edges(),
            "window_history_size": len(self._window_history),
            "cum_history_size": len(self._cum_history),
            "history_maxlen": self.history_size,
        }
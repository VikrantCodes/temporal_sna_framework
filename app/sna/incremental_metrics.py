"""Incremental event-level counters for replay/stream processing.

This is an in-memory incremental metric state, not a claim of Kafka/Flink deployment.
A directed event increments degree/edge counts in O(1); exact triangle updates are
intentionally omitted because they are O(degree(u)*degree(v)) on dense graphs.
"""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
from typing import Any

class IncrementalSNAState:
    def __init__(self):
        self.events_seen = 0
        self.edge_counts: Counter[tuple[str, str]] = Counter()
        self.in_degree: Counter[str] = Counter()
        self.out_degree: Counter[str] = Counter()
        self.first_seen: dict[str, datetime] = {}
        self.last_seen: dict[str, datetime] = {}
        self.event_latency_ms: list[float] = []
        self.started_at: datetime | None = None

    def update(self, source: Any, target: Any, timestamp: datetime, *, received_at: datetime | None = None) -> dict:
        source, target = str(source), str(target)
        if timestamp.tzinfo is None: timestamp = timestamp.replace(tzinfo=timezone.utc)
        if received_at is None: received_at = datetime.now(timezone.utc)
        if received_at.tzinfo is None: received_at = received_at.replace(tzinfo=timezone.utc)
        self.started_at = self.started_at or received_at
        self.events_seen += 1
        self.edge_counts[(source, target)] += 1
        self.out_degree[source] += 1
        self.in_degree[target] += 1
        for node in (source, target):
            self.first_seen.setdefault(node, timestamp)
            self.last_seen[node] = max(timestamp, self.last_seen.get(node, timestamp))
        latency = max(0.0, (received_at - timestamp).total_seconds() * 1000.0)
        self.event_latency_ms.append(latency)
        return self.snapshot(latest_latency_ms=latency)

    def snapshot(self, *, latest_latency_ms: float | None = None) -> dict:
        elapsed = max(1e-9, (datetime.now(timezone.utc) - self.started_at).total_seconds()) if self.started_at else 1e-9
        mutual = sum(1 for u, v in self.edge_counts if u != v and (v, u) in self.edge_counts)
        unique_edges = len(self.edge_counts)
        return {
            "events_seen": self.events_seen, "unique_directed_edges": unique_edges,
            "unique_nodes": len(set(self.in_degree) | set(self.out_degree)),
            "events_per_second_since_state_start": self.events_seen / elapsed,
            "reciprocal_edge_fraction": mutual / unique_edges if unique_edges else 0.0,
            "max_in_degree": max(self.in_degree.values(), default=0),
            "max_out_degree": max(self.out_degree.values(), default=0),
            "latest_processing_lag_ms": latest_latency_ms,
            "mean_processing_lag_ms": sum(self.event_latency_ms) / len(self.event_latency_ms) if self.event_latency_ms else 0.0,
            "latency_semantics": "received_at_minus_event_timestamp; may include source/replay delay",
        }

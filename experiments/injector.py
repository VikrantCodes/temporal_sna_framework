"""
Synthetic Anomaly Injector (Extended + Volume Metrics)
======================================================
Adds per-injection volume-change reporting.

New fields on InjectionRecord:
    baseline_events_in_window, final_events_in_window,
    net_event_change, volume_change_ratio,
    volume_preservation_success
"""

from __future__ import annotations

import logging
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from app.core.schema import CanonicalEvent
from experiments.severity import get_severity_params, SEVERITY_PARAMS

logger = logging.getLogger(__name__)


VALID_TYPES = set(SEVERITY_PARAMS.keys())
VALID_SEVERITIES = {"low", "medium", "high"}
VALID_MODES = {
    "COMMUNITY_PERTURBATION": {"densify", "sparsify", "cross_burst"},
    "NETWORK_STRUCTURAL_CHANGE": {"hub", "fragmentation", "cross_burst"},
}


# ------------------------------------------------------------------
@dataclass
class InjectionSpec:
    anomaly_type: str
    target_window: int
    severity: str = "medium"
    duration_windows: int = 1
    persist_windows: int = 0
    n_nodes: int = 0
    mode: str | None = None
    preserve_volume: bool = False
    seed: int = 42

    def validate(self) -> None:
        if self.anomaly_type not in VALID_TYPES:
            raise ValueError(f"Unknown anomaly_type: {self.anomaly_type}")
        if self.severity not in VALID_SEVERITIES:
            raise ValueError(f"Unknown severity: {self.severity}")
        if self.target_window < 0:
            raise ValueError("target_window must be >= 0")

        if self.anomaly_type == "TEMPORAL_DRIFT":
            if self.duration_windows < 0:
                self.duration_windows = 1
            if self.duration_windows == 0:
                self.duration_windows = 1
        else:
            if self.duration_windows < 1:
                raise ValueError("duration_windows must be >= 1")

        if self.mode is not None:
            allowed = VALID_MODES.get(self.anomaly_type)
            if allowed is None:
                raise ValueError(f"mode not supported for {self.anomaly_type}")
            if self.mode not in allowed:
                raise ValueError(
                    f"Invalid mode '{self.mode}' for {self.anomaly_type}; "
                    f"allowed: {allowed}"
                )


# ------------------------------------------------------------------
@dataclass
class InjectionRecord:
    injection_id: str
    seed: int
    anomaly_type: str
    severity: str
    mode: str | None
    target_window: int
    duration_windows: int
    persist_windows: int
    start_window: int
    end_window: int
    start_time: str
    end_time: str
    affected_nodes: list[str]
    affected_edges: list[tuple[str, str]]
    n_events_injected: int
    n_baseline_events_removed: int
    preserve_volume: bool
    severity_params: dict[str, Any]
    ground_truth_label: int = 1
    effective_rng_seed: int | None = None

    # --- volume metrics (filled post-injection) ---
    baseline_events_in_window: int = 0
    final_events_in_window: int = 0
    net_event_change: int = 0
    volume_change_ratio: float = 0.0
    volume_preservation_success: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "injection_id": self.injection_id,
            "seed": self.seed,
            "effective_rng_seed": self.effective_rng_seed if self.effective_rng_seed is not None else self.seed,
            "anomaly_type": self.anomaly_type,
            "severity": self.severity,
            "mode": self.mode,
            "target_window": self.target_window,
            "duration_windows": self.duration_windows,
            "persist_windows": self.persist_windows,
            "start_window": self.start_window,
            "end_window": self.end_window,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "affected_nodes": list(self.affected_nodes),
            "affected_edges": [list(e) for e in self.affected_edges],
            "n_events_injected": self.n_events_injected,
            "n_baseline_events_removed": self.n_baseline_events_removed,
            "preserve_volume": self.preserve_volume,
            "severity_params": self.severity_params,
            "ground_truth_label": self.ground_truth_label,
            # --- volume metrics ---
            "baseline_events_in_window": self.baseline_events_in_window,
            "final_events_in_window": self.final_events_in_window,
            "net_event_change": self.net_event_change,
            "volume_change_ratio": round(self.volume_change_ratio, 6),
            "volume_preservation_success": self.volume_preservation_success,
        }


# ------------------------------------------------------------------
class Injector:
    def __init__(
        self,
        window_minutes: int,
        warmup_windows: int,
        seed: int = 42,
        volume_preservation_tolerance: float = 0.05,
    ):
        self.window_minutes = int(window_minutes)
        self.warmup_windows = int(warmup_windows)
        self.seed = int(seed)
        self.tolerance = float(volume_preservation_tolerance)

    # ------------------------------------------------------------------
    def inject(
        self,
        events: list[CanonicalEvent],
        specs: list[InjectionSpec],
    ) -> tuple[list[CanonicalEvent], list[InjectionRecord]]:
        if not events:
            return [], []

        events = sorted(events, key=lambda e: e.timestamp)
        stream_start = events[0].timestamp
        stream_end = events[-1].timestamp

        user_pool = sorted({e.source_node for e in events} |
                           {e.target_node for e in events})
        if len(user_pool) < 10:
            logger.warning("[Injector] Too few unique users; skipping injections")
            return events, []

        rng = random.Random(self.seed)
        injected: list[CanonicalEvent] = list(events)
        records: list[InjectionRecord] = []

        for spec in specs:
            spec.validate()
            if spec.target_window <= self.warmup_windows + 1:
                logger.warning(
                    f"[Injector] Skipping {spec.anomaly_type} at window "
                    f"{spec.target_window} (within warm-up buffer)"
                )
                continue

            params = get_severity_params(spec.anomaly_type, spec.severity)
            handler = self._get_handler(spec.anomaly_type)
            if handler is None:
                logger.warning(f"[Injector] Type {spec.anomaly_type} not implemented")
                continue

            new_events, remove_ids, record = handler(
                spec, params, user_pool, stream_start, stream_end, rng
            )

            if spec.preserve_volume and new_events:
                n_remove_target = len(new_events)
                extra_removed = self._remove_baseline_events(
                    injected, record.start_time, record.end_time,
                    n_remove_target, rng,
                    already_removed=remove_ids,
                )
                record.n_baseline_events_removed += len(extra_removed)
                remove_ids.update(e.event_id for e in extra_removed)

            if remove_ids:
                injected = [e for e in injected if e.event_id not in remove_ids]

            injected.extend(new_events)
            records.append(record)

        injected.sort(key=lambda e: e.timestamp)

        # --- fill volume metrics for every record ---
        self._finalize_volume_metrics(events, injected, records)

        logger.info(
            f"[Injector] Injected {len(records)} anomalies | "
            f"added={sum(r.n_events_injected for r in records)} events | "
            f"removed={sum(r.n_baseline_events_removed for r in records)} baseline events"
        )
        return injected, records

    # ------------------------------------------------------------------
    def _finalize_volume_metrics(
        self,
        original_events: list[CanonicalEvent],
        injected_events: list[CanonicalEvent],
        records: list[InjectionRecord],
    ) -> None:
        for rec in records:
            start = datetime.fromisoformat(rec.start_time)
            end = datetime.fromisoformat(rec.end_time)
            baseline = sum(1 for e in original_events if start <= e.timestamp < end)
            final = sum(1 for e in injected_events if start <= e.timestamp < end)
            net = rec.n_events_injected - rec.n_baseline_events_removed
            ratio = abs(final - baseline) / max(baseline, 1)

            rec.baseline_events_in_window = baseline
            rec.final_events_in_window = final
            rec.net_event_change = net
            rec.volume_change_ratio = ratio
            rec.volume_preservation_success = ratio <= self.tolerance

    # ------------------------------------------------------------------
    def _get_handler(self, anomaly_type: str):
        return {
            "NODE_ACTIVITY_BURST": self._inject_node_activity_burst,
            "EDGE_BURST": self._inject_edge_burst,
            "COORDINATED_GROUP": self._inject_coordinated_group,
            "COMMUNITY_PERTURBATION": self._inject_community_perturbation,
            "TEMPORAL_DRIFT": self._inject_temporal_drift,
            "NETWORK_STRUCTURAL_CHANGE": self._inject_network_structural_change,
        }.get(anomaly_type)

    # ------------------------------------------------------------------
    # Helpers (unchanged)
    # ------------------------------------------------------------------
    def _window_start(self, stream_start, window_index):
        return stream_start + timedelta(minutes=self.window_minutes * window_index)

    def _window_end(self, stream_start, window_index, span=1):
        return stream_start + timedelta(
            minutes=self.window_minutes * (window_index + span)
        )

    def _random_timestamp(self, start, end, rng):
        span = (end - start).total_seconds()
        if span <= 0:
            return start
        return start + timedelta(seconds=rng.uniform(0, span))

    def _synthetic(self, src, tgt, ts, marker):
        return CanonicalEvent(
            event_id=uuid.uuid4().hex,
            timestamp=ts,
            source_node=src,
            target_node=tgt,
            interaction_type="mention",
            weight=1.0,
            metadata={"synthetic": True, "marker": marker},
        )

    def _remove_baseline_events(
        self, events, start_iso, end_iso, n, rng, already_removed
    ):
        start = datetime.fromisoformat(start_iso)
        end = datetime.fromisoformat(end_iso)
        candidates = [
            e for e in events
            if start <= e.timestamp < end
            and not e.metadata.get("synthetic", False)
            and e.event_id not in already_removed
        ]
        if not candidates:
            return []
        k = min(n, len(candidates))
        return rng.sample(candidates, k)

    # ------------------------------------------------------------------
    # Handlers (identical to previous version — no logic changes)
    # ------------------------------------------------------------------
    def _inject_node_activity_burst(self, spec, params, user_pool, stream_start, stream_end, rng):
        n_events = int(params["n_events"])
        n_nodes = min(int(params["n_nodes"]), max(1, len(user_pool) - 1))
        targets = rng.sample(user_pool, n_nodes)
        w_start = self._window_start(stream_start, spec.target_window)
        w_end = self._window_end(stream_start, spec.target_window, spec.duration_windows)
        new_events = []
        edges = set()
        for _ in range(n_events):
            src = rng.choice(targets)
            tgt = rng.choice([u for u in user_pool if u != src])
            ts = self._random_timestamp(w_start, w_end, rng)
            new_events.append(self._synthetic(src, tgt, ts, f"node_burst:w{spec.target_window}"))
            edges.add((src, tgt))
        record = InjectionRecord(
            injection_id=f"inj_{uuid.uuid4().hex[:8]}",
            seed=spec.seed, anomaly_type=spec.anomaly_type, severity=spec.severity,
            mode=None, target_window=spec.target_window,
            duration_windows=spec.duration_windows, persist_windows=0,
            start_window=spec.target_window,
            end_window=spec.target_window + spec.duration_windows - 1,
            start_time=w_start.isoformat(), end_time=w_end.isoformat(),
            affected_nodes=targets, affected_edges=list(edges)[:50],
            n_events_injected=len(new_events), n_baseline_events_removed=0,
            preserve_volume=spec.preserve_volume, severity_params=params,
        )
        return new_events, set(), record

    def _inject_edge_burst(self, spec, params, user_pool, stream_start, stream_end, rng):
        n_events = int(params["n_events"])
        u, v = rng.sample(user_pool, 2)
        w_start = self._window_start(stream_start, spec.target_window)
        w_end = self._window_end(stream_start, spec.target_window, spec.duration_windows)
        new_events = [
            self._synthetic(u, v, self._random_timestamp(w_start, w_end, rng),
                            f"edge_burst:w{spec.target_window}")
            for _ in range(n_events)
        ]
        record = InjectionRecord(
            injection_id=f"inj_{uuid.uuid4().hex[:8]}",
            seed=spec.seed, anomaly_type=spec.anomaly_type, severity=spec.severity,
            mode=None, target_window=spec.target_window,
            duration_windows=spec.duration_windows, persist_windows=0,
            start_window=spec.target_window,
            end_window=spec.target_window + spec.duration_windows - 1,
            start_time=w_start.isoformat(), end_time=w_end.isoformat(),
            affected_nodes=[u, v], affected_edges=[(u, v)],
            n_events_injected=len(new_events), n_baseline_events_removed=0,
            preserve_volume=spec.preserve_volume, severity_params=params,
        )
        return new_events, set(), record

    def _inject_coordinated_group(self, spec, params, user_pool, stream_start, stream_end, rng):
        n_events = int(params["n_events"])
        n_nodes = min(int(params["n_nodes"]), len(user_pool) - 1)
        group = rng.sample(user_pool, n_nodes)
        w_start = self._window_start(stream_start, spec.target_window)
        w_end = self._window_end(stream_start, spec.target_window, spec.duration_windows)
        new_events = []
        edges = set()
        for _ in range(n_events):
            u, v = rng.sample(group, 2)
            ts = self._random_timestamp(w_start, w_end, rng)
            new_events.append(self._synthetic(u, v, ts, f"coord_group:w{spec.target_window}"))
            edges.add((u, v))
        record = InjectionRecord(
            injection_id=f"inj_{uuid.uuid4().hex[:8]}",
            seed=spec.seed, anomaly_type=spec.anomaly_type, severity=spec.severity,
            mode=None, target_window=spec.target_window,
            duration_windows=spec.duration_windows, persist_windows=0,
            start_window=spec.target_window,
            end_window=spec.target_window + spec.duration_windows - 1,
            start_time=w_start.isoformat(), end_time=w_end.isoformat(),
            affected_nodes=group, affected_edges=list(edges)[:100],
            n_events_injected=len(new_events), n_baseline_events_removed=0,
            preserve_volume=spec.preserve_volume, severity_params=params,
        )
        return new_events, set(), record

    def _inject_community_perturbation(self, spec, params, user_pool, stream_start, stream_end, rng):
        mode = spec.mode or "densify"
        n_events = int(params["n_events"])
        n_nodes = min(int(params["n_nodes"]), len(user_pool) - 1)
        subset = rng.sample(user_pool, n_nodes)
        subset_set = set(subset)
        outsiders = [u for u in user_pool if u not in subset_set]
        w_start = self._window_start(stream_start, spec.target_window)
        w_end = self._window_end(stream_start, spec.target_window, spec.duration_windows)
        new_events = []
        edges = set()
        if mode == "densify":
            for _ in range(n_events):
                u, v = rng.sample(subset, 2)
                ts = self._random_timestamp(w_start, w_end, rng)
                new_events.append(self._synthetic(u, v, ts, f"community_densify:w{spec.target_window}"))
                edges.add((u, v))
        elif mode == "cross_burst":
            if not outsiders:
                outsiders = user_pool
            for _ in range(n_events):
                u = rng.choice(subset); v = rng.choice(outsiders)
                ts = self._random_timestamp(w_start, w_end, rng)
                new_events.append(self._synthetic(u, v, ts, f"community_cross:w{spec.target_window}"))
                edges.add((u, v))
        record = InjectionRecord(
            injection_id=f"inj_{uuid.uuid4().hex[:8]}",
            seed=spec.seed, anomaly_type=spec.anomaly_type, severity=spec.severity,
            mode=mode, target_window=spec.target_window,
            duration_windows=spec.duration_windows, persist_windows=0,
            start_window=spec.target_window,
            end_window=spec.target_window + spec.duration_windows - 1,
            start_time=w_start.isoformat(), end_time=w_end.isoformat(),
            affected_nodes=subset, affected_edges=list(edges)[:100],
            n_events_injected=len(new_events), n_baseline_events_removed=0,
            preserve_volume=spec.preserve_volume, severity_params=params,
        )
        return new_events, set(), record

    def _inject_temporal_drift(self, spec, params, user_pool, stream_start, stream_end, rng):
        ramp_windows = int(params["ramp_windows"])
        persist_windows = int(params["persist_windows"])
        events_per_window = int(params["events_per_window"])
        total_windows = ramp_windows + persist_windows
        start_w = spec.target_window
        end_w = start_w + total_windows - 1
        affected_nodes = rng.sample(user_pool, min(6, len(user_pool) - 1))
        edges = set()
        new_events = []
        for i in range(total_windows):
            n_this = events_per_window * (i + 1) if i < ramp_windows else events_per_window * ramp_windows
            w_start = self._window_start(stream_start, start_w + i)
            w_end = self._window_end(stream_start, start_w + i, 1)
            for _ in range(n_this):
                u = rng.choice(affected_nodes)
                v = rng.choice([x for x in user_pool if x != u])
                ts = self._random_timestamp(w_start, w_end, rng)
                new_events.append(self._synthetic(u, v, ts, f"drift:{i}:w{start_w + i}"))
                edges.add((u, v))
        record = InjectionRecord(
            injection_id=f"inj_{uuid.uuid4().hex[:8]}",
            seed=spec.seed, anomaly_type=spec.anomaly_type, severity=spec.severity,
            mode=None, target_window=spec.target_window,
            duration_windows=ramp_windows, persist_windows=persist_windows,
            start_window=start_w, end_window=end_w,
            start_time=self._window_start(stream_start, start_w).isoformat(),
            end_time=self._window_end(stream_start, end_w, 1).isoformat(),
            affected_nodes=affected_nodes, affected_edges=list(edges)[:100],
            n_events_injected=len(new_events), n_baseline_events_removed=0,
            preserve_volume=spec.preserve_volume, severity_params=params,
        )
        return new_events, set(), record

    def _inject_network_structural_change(self, spec, params, user_pool, stream_start, stream_end, rng):
        mode = spec.mode or "hub"
        n_events = int(params["n_events"])
        w_start = self._window_start(stream_start, spec.target_window)
        w_end = self._window_end(stream_start, spec.target_window, spec.duration_windows)
        new_events = []
        edges = set()
        affected_nodes = []
        if mode == "hub":
            hub = rng.choice(user_pool)
            affected_nodes = [hub]
            for _ in range(n_events):
                other = rng.choice([u for u in user_pool if u != hub])
                src, tgt = (hub, other) if rng.random() < 0.5 else (other, hub)
                ts = self._random_timestamp(w_start, w_end, rng)
                new_events.append(self._synthetic(src, tgt, ts, f"net_hub:w{spec.target_window}"))
                edges.add((src, tgt))
        elif mode == "fragmentation":
            k = max(3, len(user_pool) // 10)
            subset = rng.sample(user_pool, k)
            affected_nodes = subset
            others = [u for u in user_pool if u not in set(subset)]
            for _ in range(n_events):
                u = rng.choice(subset)
                v = rng.choice(others) if others else rng.choice(subset)
                ts = self._random_timestamp(w_start, w_end, rng)
                new_events.append(self._synthetic(u, v, ts, f"net_frag:w{spec.target_window}"))
                edges.add((u, v))
        elif mode == "cross_burst":
            k = max(3, len(user_pool) // 10)
            group_a = rng.sample(user_pool, k)
            rest = [u for u in user_pool if u not in set(group_a)]
            group_b = rng.sample(rest, min(k, len(rest))) if rest else group_a
            affected_nodes = group_a + group_b
            for _ in range(n_events):
                u = rng.choice(group_a); v = rng.choice(group_b)
                ts = self._random_timestamp(w_start, w_end, rng)
                new_events.append(self._synthetic(u, v, ts, f"net_cross:w{spec.target_window}"))
                edges.add((u, v))
        record = InjectionRecord(
            injection_id=f"inj_{uuid.uuid4().hex[:8]}",
            seed=spec.seed, anomaly_type=spec.anomaly_type, severity=spec.severity,
            mode=mode, target_window=spec.target_window,
            duration_windows=spec.duration_windows, persist_windows=0,
            start_window=spec.target_window,
            end_window=spec.target_window + spec.duration_windows - 1,
            start_time=w_start.isoformat(), end_time=w_end.isoformat(),
            affected_nodes=affected_nodes, affected_edges=list(edges)[:100],
            n_events_injected=len(new_events), n_baseline_events_removed=0,
            preserve_volume=spec.preserve_volume, severity_params=params,
        )
        return new_events, set(), record
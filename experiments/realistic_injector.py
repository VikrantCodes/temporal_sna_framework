"""Deterministic, timeline-aware synthetic anomaly injection for Temporal SNA.

This additive injector retains the public InjectionSpec/InjectionRecord schema
while correcting future-node leakage, injection randomness, time-window alignment,
interaction-type realism, sparsification and bridge-removal semantics.
"""
from __future__ import annotations

import hashlib
import logging
import random
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from app.core.schema import CanonicalEvent
from experiments.injector import (
    Injector as _LegacyInjector,
    InjectionRecord,
    InjectionSpec,
)
from experiments.severity import get_severity_params

logger = logging.getLogger(__name__)

REDUCTIVE_MODES = {
    ("COMMUNITY_PERTURBATION", "sparsify"),
    ("NETWORK_STRUCTURAL_CHANGE", "fragmentation"),
}


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _stable_int(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _stable_hex(*parts: Any, length: int = 24) -> str:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


class RealisticTemporalInjector(_LegacyInjector):
    """Improved drop-in injector. Baseline events are never edited in place."""

    injector_version = "realistic_temporal_v3"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._active_rng: random.Random | None = None
        self._active_injection_id = ""
        self._active_spec: InjectionSpec | None = None
        self._active_index = 0
        self._event_counter = 0
        self._historical_type_values: list[str] = ["mention"]
        self._historical_type_weights: list[int] = [1]
        self._original_events: list[CanonicalEvent] = []
        self._stream_anchor: datetime | None = None
        self._window_seconds = max(1, int(self.window_minutes) * 60)

    def _synthetic(self, src, tgt, ts, marker):
        """Create a reproducible synthetic event with empirical past-only type."""
        self._event_counter += 1
        rng = self._active_rng or random.Random(self.seed)
        values = self._historical_type_values or ["mention"]
        weights = self._historical_type_weights or [1]
        interaction_type = rng.choices(values, weights=weights, k=1)[0]
        injection_id = self._active_injection_id or "manual"
        event_id = "syn_" + _stable_hex(
            self.injector_version, injection_id, self._event_counter,
            src, tgt, _aware_utc(ts).isoformat(), marker, length=28,
        )
        spec = self._active_spec
        metadata = {
            "synthetic": True,
            "marker": marker,
            "injection_id": injection_id,
            "anomaly_type": spec.anomaly_type if spec else "UNKNOWN",
            "severity": spec.severity if spec else "unknown",
            "injector_version": self.injector_version,
            "effective_rng_seed": getattr(self, "_active_effective_seed", self.seed),
        }
        return CanonicalEvent(
            event_id=event_id,
            timestamp=_aware_utc(ts),
            source_node=str(src),
            target_node=str(tgt),
            interaction_type=str(interaction_type),
            weight=1.0,
            metadata=metadata,
        )

    def _history_for_spec(self, original_events, target_start):
        history = [
            e for e in original_events
            if _aware_utc(e.timestamp) < target_start
            and not (getattr(e, "metadata", {}) or {}).get("synthetic", False)
        ]
        users = sorted({str(e.source_node) for e in history} | {str(e.target_node) for e in history})
        counts = Counter(str(e.interaction_type).strip().lower() for e in history if str(e.interaction_type).strip())
        if not counts:
            counts = Counter({"mention": 1})
        self._historical_type_values = sorted(counts)
        self._historical_type_weights = [counts[k] for k in self._historical_type_values]
        return history, users

    def _window_id(self, event: CanonicalEvent, anchor: datetime | None = None) -> int:
        """Return the canonical replay-window index for an event timestamp."""
        anchor = _aware_utc(anchor or self._stream_anchor or event.timestamp)
        return int((_aware_utc(event.timestamp) - anchor).total_seconds() // self._window_seconds)

    @staticmethod
    def _evenly_spaced_subset(events: list[CanonicalEvent], keep_n: int) -> list[CanonicalEvent]:
        """Deterministically thin an over-budget window without front-loading it."""
        ordered = sorted(events, key=lambda e: (_aware_utc(e.timestamp), str(e.event_id)))
        if keep_n >= len(ordered):
            return ordered
        if keep_n <= 0:
            return []
        if keep_n == 1:
            return [ordered[(len(ordered) - 1) // 2]]
        indices = sorted({round(i * (len(ordered) - 1) / (keep_n - 1)) for i in range(keep_n)})
        # Rounding can only reduce uniqueness for extreme values; fill deterministically.
        if len(indices) != keep_n:
            selected = set(indices)
            for idx in range(len(ordered)):
                if idx not in selected:
                    indices.append(idx)
                    selected.add(idx)
                    if len(indices) == keep_n:
                        break
            indices.sort()
        return [ordered[i] for i in indices]

    def _cap_additions_by_source_window(
        self,
        new_events: list[CanonicalEvent],
        anchor: datetime,
        already_removed: set[str] | None = None,
    ) -> tuple[list[CanonicalEvent], dict[str, Any]]:
        """Cap requested additions to a per-window source-event budget.

        The cap is applied in both the volume-changing and volume-preserved
        conditions. That keeps anomaly realization intensity paired: the
        preserved condition replaces each retained synthetic event with one
        source event from the same canonical window rather than silently
        reducing only the preserved condition's anomaly strength.
        """
        if not new_events:
            return [], {"requested_total": 0, "realized_total": 0, "windows": []}

        source_counts = Counter(self._window_id(event, anchor) for event in self._original_events)
        removed_counts: Counter[int] = Counter()
        removed_ids = already_removed or set()
        for event in self._original_events:
            if event.event_id in removed_ids:
                removed_counts[self._window_id(event, anchor)] += 1

        by_window: dict[int, list[CanonicalEvent]] = {}
        for event in new_events:
            by_window.setdefault(self._window_id(event, anchor), []).append(event)

        kept: list[CanonicalEvent] = []
        window_audit: list[dict[str, int]] = []
        for window_id in sorted(by_window):
            group = by_window[window_id]
            source_n = int(source_counts.get(window_id, 0))
            budget = max(0, source_n - int(removed_counts.get(window_id, 0)))
            if source_n <= 0:
                raise ValueError(
                    f"Cannot create a paired anomaly in empty source window {window_id}; "
                    "select a target window with observed baseline events."
                )
            realized = min(len(group), budget)
            chosen = self._evenly_spaced_subset(group, realized)
            if not chosen:
                raise ValueError(
                    f"No synthetic events fit source-volume budget in window {window_id}; "
                    "the paired anomaly cannot be represented without changing volume."
                )
            kept.extend(chosen)
            window_audit.append({
                "window_id": int(window_id),
                "source_events": source_n,
                "requested_synthetic_events": len(group),
                "realized_synthetic_events": len(chosen),
                "capped_events": len(group) - len(chosen),
            })

        kept.sort(key=lambda e: (_aware_utc(e.timestamp), str(e.event_id)))
        return kept, {
            "requested_total": len(new_events),
            "realized_total": len(kept),
            "capped_total": len(new_events) - len(kept),
            "windows": window_audit,
        }

    def inject(self, events: list[CanonicalEvent], specs: list[InjectionSpec]):
        """Inject anomaly specs using a replay-aligned clock and per-spec RNGs."""
        if not events:
            return [], []
        original = sorted(
            list(events),
            key=lambda e: (_aware_utc(e.timestamp), str(e.event_id)),
        )
        first_ts = _aware_utc(original[0].timestamp)
        last_ts = _aware_utc(original[-1].timestamp)
        anchor_epoch = int(first_ts.timestamp()) // self._window_seconds * self._window_seconds
        anchor = datetime.fromtimestamp(anchor_epoch, tz=timezone.utc)
        last_epoch = int(last_ts.timestamp()) // self._window_seconds * self._window_seconds
        available_windows = (last_epoch - anchor_epoch) // self._window_seconds + 1
        self._stream_anchor = anchor
        self._window_seconds = max(1, int(self.window_minutes) * 60)
        self._original_events = original

        injected = list(original)
        records: list[InjectionRecord] = []
        for spec_index, spec in enumerate(specs):
            spec.validate()
            if int(spec.target_window) <= self.warmup_windows + 1:
                logger.warning(
                    "[InjectorV2] Skip %s at window %s: inside warm-up buffer",
                    spec.anomaly_type, spec.target_window,
                )
                continue

            params = get_severity_params(spec.anomaly_type, spec.severity)
            if spec.anomaly_type == "TEMPORAL_DRIFT":
                span = int(params["ramp_windows"]) + int(params["persist_windows"])
            else:
                span = int(spec.duration_windows)
            if span < 1 or int(spec.target_window) + span > available_windows:
                raise ValueError(
                    f"Injection {spec.anomaly_type} target={spec.target_window} span={span} "
                    f"exceeds replay window range [0, {available_windows - 1}]"
                )

            target_start = anchor + __import__("datetime").timedelta(
                seconds=self._window_seconds * int(spec.target_window)
            )
            history, users = self._history_for_spec(original, target_start)
            if len(users) < 2:
                raise ValueError(
                    f"Not enough historically observed nodes before window {spec.target_window}; "
                    "at least two are required for a realistic injection"
                )

            effective_seed = _stable_int(
                self.seed, spec.seed, spec_index, spec.anomaly_type,
                spec.severity, spec.mode or "", spec.target_window,
                spec.duration_windows, spec.persist_windows,
            )
            rng = random.Random(effective_seed)
            injection_id = "inj_" + _stable_hex(
                self.injector_version, effective_seed, spec_index,
                spec.anomaly_type, spec.target_window, spec.severity, spec.mode or "",
                length=16,
            )
            self._active_rng = rng
            self._active_injection_id = injection_id
            self._active_spec = spec
            self._active_index = spec_index
            self._active_effective_seed = effective_seed
            self._event_counter = 0

            handler = self._get_handler(spec.anomaly_type)
            if handler is None:
                raise ValueError(f"No injector handler for {spec.anomaly_type}")
            new_events, remove_ids, record = handler(
                spec, params, users, anchor, last_ts, rng
            )
            record.injection_id = injection_id
            record.seed = int(spec.seed)
            record.effective_rng_seed = effective_seed
            record.affected_nodes = sorted(set(str(x) for x in record.affected_nodes))
            record.affected_edges = sorted({(str(a), str(b)) for a, b in record.affected_edges})
            record.severity_params = dict(record.severity_params or {})
            record.severity_params["injector_version"] = self.injector_version
            record.severity_params["effective_duration_windows"] = span

            mode = str(spec.mode or "")
            reductive = (spec.anomaly_type, mode) in REDUCTIVE_MODES

            # Apply the same source-window event budget in BOTH paired conditions.
            # A volume-preserved run must not end up with weaker anomalies merely
            # because a source window lacked enough events to replace all requests.
            if new_events and not reductive:
                requested_n = len(new_events)
                new_events, budget_audit = self._cap_additions_by_source_window(
                    new_events, anchor, already_removed=remove_ids
                )
                record.severity_params["event_volume_budget"] = budget_audit
                record.severity_params["requested_generated_event_count"] = requested_n
                record.severity_params["realized_generated_event_count"] = len(new_events)
                record.severity_params["realization_fraction"] = len(new_events) / max(requested_n, 1)
                # Additive handlers' affected edges must describe the events that
                # actually survive the common event budget, not discarded proposals.
                record.affected_edges = sorted({
                    (str(e.source_node), str(e.target_node)) for e in new_events
                })

            if spec.preserve_volume and new_events and not reductive:
                # Replace exactly the retained additions using baseline events in
                # the SAME canonical window. Never silently accept a short removal.
                by_window: dict[int, int] = {}
                for event in new_events:
                    wid = self._window_id(event, anchor)
                    by_window[wid] = by_window.get(wid, 0) + 1
                for wid, count in sorted(by_window.items()):
                    start = anchor + __import__("datetime").timedelta(seconds=wid * self._window_seconds)
                    end = start + __import__("datetime").timedelta(seconds=self._window_seconds)
                    extra = self._remove_baseline_events(
                        injected, start.isoformat(), end.isoformat(), count,
                        rng, already_removed=remove_ids,
                    )
                    if len(extra) != count:
                        available = sum(
                            1 for event in injected
                            if start <= _aware_utc(event.timestamp) < end
                            and not (getattr(event, "metadata", {}) or {}).get("synthetic", False)
                            and event.event_id not in remove_ids
                        )
                        raise ValueError(
                            f"Volume-preserving injection {injection_id} could replace only "
                            f"{len(extra)}/{count} events in window {wid} (available={available}); "
                            "paired runs must choose a target window with sufficient source volume."
                        )
                    remove_ids.update(e.event_id for e in extra)
                record.severity_params["volume_preservation_method"] = "exact_per_window_baseline_replacement"
            elif spec.preserve_volume and reductive:
                record.severity_params["volume_preservation_method"] = "per_window_rewiring"
            else:
                record.severity_params.setdefault("volume_preservation_method", "not_requested")

            if remove_ids:
                injected = [e for e in injected if e.event_id not in remove_ids]
            injected.extend(new_events)
            record.n_events_injected = len(new_events)
            record.n_baseline_events_removed = len(remove_ids)
            records.append(record)

        # Stable sorting preserves baseline order for equal timestamps and makes
        # repeated runs byte-stable when baseline input ordering is unchanged.
        injected.sort(key=lambda e: _aware_utc(e.timestamp))
        self._finalize_volume_metrics(original, injected, records)
        logger.info(
            "[InjectorV2] Injected %d anomalies | added=%d events | removed=%d baseline events",
            len(records), sum(r.n_events_injected for r in records),
            sum(r.n_baseline_events_removed for r in records),
        )
        self._active_rng = None
        self._active_spec = None
        self._active_injection_id = ""
        return injected, records

    def record_to_dict(self, record: InjectionRecord) -> dict[str, Any]:
        result = record.to_dict()
        result["effective_rng_seed"] = getattr(record, "effective_rng_seed", record.seed)
        result["injector_version"] = self.injector_version
        return result

    def _get_handler(self, anomaly_type: str):
        extended = {
            "STAR_PATTERN": self._inject_structural_family,
            "BRIDGE_NODE": self._inject_structural_family,
            "CASCADE_SHAPE": self._inject_structural_family,
            "SOCKPUPPET_CLUSTER": self._inject_structural_family,
        }
        return extended.get(anomaly_type) or super()._get_handler(anomaly_type)

    def _inject_structural_family(self, spec, params, user_pool, stream_start, stream_end, rng):
        """Generate reproducible structural-proxy anomalies; never asserts real identity."""
        import datetime as dt
        family = spec.anomaly_type
        start = self._window_start(stream_start, spec.target_window)
        end = self._window_end(stream_start, spec.target_window, max(1, int(spec.duration_windows)))
        n_nodes = max(2, min(int(params.get("n_nodes", 6)), len(user_pool)))
        pool = list(user_pool)
        rng.shuffle(pool)
        chosen = pool[:n_nodes]
        edges = []
        if family == "STAR_PATTERN":
            center = chosen[0]
            for i in range(1, len(chosen)):
                edges.extend([(center, chosen[i]), (chosen[i], center)])
        elif family == "BRIDGE_NODE":
            # One broker connects two disjoint cohorts; community labels are not assumed.
            bridge = chosen[0]
            split = max(1, (len(chosen) - 1) // 2)
            left, right = chosen[1:1 + split], chosen[1 + split:]
            if not right: right = [chosen[-1]]
            edges.extend((bridge, node) for node in left)
            edges.extend((node, bridge) for node in right)
        elif family == "CASCADE_SHAPE":
            edges.extend((chosen[i], chosen[i + 1]) for i in range(len(chosen) - 1))
        else:  # SOCKPUPPET_CLUSTER: coordinated structural proxy, not proof of shared operator.
            coordinator = chosen[0]
            edges.extend((coordinator, node) for node in chosen[1:])
            edges.extend((node, chosen[(i + 2) % len(chosen)]) for i, node in enumerate(chosen[1:]) if node != chosen[(i + 2) % len(chosen)])
        requested = max(len(edges), int(params.get("n_events", len(edges))))
        if not edges:
            edges = [(chosen[0], chosen[1])]
        proposals = []
        for i in range(requested):
            u, v = edges[i % len(edges)]
            ts = self._random_timestamp(start, end, rng)
            proposals.append(self._synthetic(u, v, ts, f"{family.lower()}:w{spec.target_window}:structural_proxy"))
        record = InjectionRecord(
            injection_id=self._active_injection_id, seed=int(spec.seed),
            anomaly_type=family, severity=spec.severity, mode=spec.mode,
            target_window=spec.target_window, duration_windows=spec.duration_windows,
            persist_windows=spec.persist_windows, start_window=spec.target_window,
            end_window=spec.target_window + max(1, int(spec.duration_windows)) - 1,
            start_time=start.isoformat(), end_time=end.isoformat(),
            affected_nodes=[str(n) for n in chosen],
            affected_edges=sorted(set((str(u), str(v)) for u, v in edges)),
            n_events_injected=len(proposals), n_baseline_events_removed=0,
            preserve_volume=bool(spec.preserve_volume),
            severity_params={**params, "structural_proxy_only": True,
                             "identity_or_content_inference": False,
                             "requested_edges": len(edges), "requested_events": requested},
        )
        return proposals, set(), record

    def _inject_community_perturbation(self, spec, params, user_pool, stream_start, stream_end, rng):
        mode = spec.mode or "densify"
        if mode != "sparsify":
            return super()._inject_community_perturbation(
                spec, params, user_pool, stream_start, stream_end, rng
            )

        import datetime as dt
        n_nodes = max(2, min(int(params.get("n_nodes", 5)), len(user_pool)))
        w_start = self._window_start(stream_start, spec.target_window)
        span = int(spec.duration_windows)
        w_end = self._window_end(stream_start, spec.target_window, span)
        known = set(user_pool)
        target_events = [
            e for e in self._original_events
            if w_start <= _aware_utc(e.timestamp) < w_end
            and not (e.metadata or {}).get("synthetic", False)
            and str(e.source_node) in known and str(e.target_node) in known
            and str(e.source_node) != str(e.target_node)
        ]
        if not target_events:
            raise ValueError(f"Cannot sparsify window {spec.target_window}: no baseline edges to remove")
        # Select an historically-known, high-activity cohort from this window's
        # existing events; unlike sampling the whole historical user universe,
        # this targets edges that actually exist and can be removed.
        activity = Counter()
        for event in target_events:
            activity[str(event.source_node)] += 1
            activity[str(event.target_node)] += 1
        active_users = sorted(activity, key=lambda user: (-activity[user], user))
        subset = sorted(active_users[:min(n_nodes, len(active_users))])
        subset_set = set(subset)
        removable = [
            e for e in target_events
            if str(e.source_node) in subset_set and str(e.target_node) in subset_set
        ]
        if not removable:
            anchor_edge = rng.choice(target_events)
            subset_set.update((str(anchor_edge.source_node), str(anchor_edge.target_node)))
            subset = sorted(subset_set)
            removable = [anchor_edge]
        rng.shuffle(removable)
        removed = removable[:min(int(params["n_events"]), len(removable))]
        remove_ids = {e.event_id for e in removed}
        new_events = []
        outsiders = [u for u in user_pool if u not in subset_set]
        if spec.preserve_volume:
            if len(outsiders) < 2:
                raise ValueError("Volume-preserved sparsification needs at least two control nodes outside the affected group")
            for event in removed:
                u, v = rng.sample(outsiders, 2)
                new_events.append(self._synthetic(u, v, _aware_utc(event.timestamp), f"community_sparsify_rewire:w{spec.target_window}"))
        edges = {(str(e.source_node), str(e.target_node)) for e in removed}
        edges.update((e.source_node, e.target_node) for e in new_events)
        record = InjectionRecord(
            injection_id=self._active_injection_id, seed=int(spec.seed),
            anomaly_type=spec.anomaly_type, severity=spec.severity, mode=mode,
            target_window=spec.target_window, duration_windows=spec.duration_windows,
            persist_windows=0, start_window=spec.target_window,
            end_window=spec.target_window + span - 1,
            start_time=w_start.isoformat(), end_time=w_end.isoformat(),
            affected_nodes=subset, affected_edges=sorted(edges),
            n_events_injected=len(new_events), n_baseline_events_removed=len(remove_ids),
            preserve_volume=spec.preserve_volume, severity_params={
                **params, "actual_removed_edges": len(remove_ids),
                "requested_removed_edges": int(params["n_events"]),
                "volume_preservation_method": "per_window_rewiring" if spec.preserve_volume else "not_requested",
            },
        )
        return new_events, remove_ids, record

    def _inject_network_structural_change(self, spec, params, user_pool, stream_start, stream_end, rng):
        mode = spec.mode or "hub"
        if mode != "fragmentation":
            return super()._inject_network_structural_change(
                spec, params, user_pool, stream_start, stream_end, rng
            )

        w_start = self._window_start(stream_start, spec.target_window)
        span = int(spec.duration_windows)
        w_end = self._window_end(stream_start, spec.target_window, span)
        known = set(user_pool)
        target_events = [
            e for e in self._original_events
            if w_start <= _aware_utc(e.timestamp) < w_end
            and not (e.metadata or {}).get("synthetic", False)
            and str(e.source_node) in known and str(e.target_node) in known
            and str(e.source_node) != str(e.target_node)
        ]
        crossing = []
        if target_events:
            # Partition only nodes already known before the anomaly window, and
            # prefer nodes active in this target window so bridge removal changes
            # actual topology rather than removing arbitrary historical IDs.
            active_nodes = sorted({str(e.source_node) for e in target_events} | {str(e.target_node) for e in target_events})
            if len(active_nodes) < 2:
                raise ValueError(f"Cannot fragment window {spec.target_window}: fewer than two active known nodes")
            desired = max(2, min(int(len(active_nodes) * float(params.get("fraction", 0.15))), len(active_nodes) - 1))
            group_list = sorted(rng.sample(active_nodes, desired))
            group_set = set(group_list)
            crossing = [
                e for e in target_events
                if (str(e.source_node) in group_set) != (str(e.target_node) in group_set)
            ]
            if not crossing:
                edge = rng.choice(target_events)
                group_set = {str(edge.source_node)}
                group_list = sorted(group_set)
                crossing = [edge]
        else:
            raise ValueError(f"Cannot fragment window {spec.target_window}: no baseline edges to remove")
        rng.shuffle(crossing)
        removed = crossing[:min(int(params["n_events"]), len(crossing))]
        remove_ids = {e.event_id for e in removed}
        new_events = []
        group_set = set(group_list)
        outsiders = [u for u in user_pool if u not in group_set]
        if spec.preserve_volume:
            if len(group_set) < 2 or len(outsiders) < 2:
                raise ValueError("Volume-preserved fragmentation requires at least two nodes on each side")
            for event in removed:
                side = group_list if rng.random() < 0.5 else outsiders
                u, v = rng.sample(side, 2)
                new_events.append(self._synthetic(u, v, _aware_utc(event.timestamp), f"network_fragmentation_rewire:w{spec.target_window}"))
        edges = {(str(e.source_node), str(e.target_node)) for e in removed}
        edges.update((e.source_node, e.target_node) for e in new_events)
        record = InjectionRecord(
            injection_id=self._active_injection_id, seed=int(spec.seed),
            anomaly_type=spec.anomaly_type, severity=spec.severity, mode=mode,
            target_window=spec.target_window, duration_windows=spec.duration_windows,
            persist_windows=0, start_window=spec.target_window,
            end_window=spec.target_window + span - 1,
            start_time=w_start.isoformat(), end_time=w_end.isoformat(),
            affected_nodes=sorted(group_set), affected_edges=sorted(edges),
            n_events_injected=len(new_events), n_baseline_events_removed=len(remove_ids),
            preserve_volume=spec.preserve_volume, severity_params={
                **params, "actual_removed_bridges": len(remove_ids),
                "requested_removed_bridges": int(params["n_events"]),
                "volume_preservation_method": "per_window_rewiring" if spec.preserve_volume else "not_requested",
            },
        )
        return new_events, remove_ids, record

    def _finalize_volume_metrics(self, original_events, injected_events, records):
        """Audit event counts on the SAME global replay-window boundaries as injection.

        The old timestamp-interval walk could compare an episode-total count that
        balanced out while an individual canonical window did not. This method
        computes each window from the single stream anchor used by the injector.
        """
        import datetime as dt
        anchor = self._stream_anchor
        if anchor is None:
            return super()._finalize_volume_metrics(original_events, injected_events, records)
        delta_seconds = int(self._window_seconds)
        original_counts = Counter(self._window_id(e, anchor) for e in original_events)
        final_counts = Counter(self._window_id(e, anchor) for e in injected_events)

        for rec in records:
            try:
                start_w = int(rec.start_window)
                end_w = int(rec.end_window)
            except (TypeError, ValueError):
                start_time = _aware_utc(datetime.fromisoformat(rec.start_time))
                end_time = _aware_utc(datetime.fromisoformat(rec.end_time))
                start_w = self._window_id(CanonicalEvent(
                    event_id="__boundary_start__", timestamp=start_time,
                    source_node="__boundary__", target_node="__boundary__",
                    interaction_type="mention"), anchor)
                end_w = self._window_id(CanonicalEvent(
                    event_id="__boundary_end__", timestamp=end_time - dt.timedelta(microseconds=1),
                    source_node="__boundary__", target_node="__boundary__",
                    interaction_type="mention"), anchor)
            if end_w < start_w:
                raise ValueError(f"Invalid injector record window range: {start_w}..{end_w}")

            per_window = []
            worst_ratio = 0.0
            baseline_total = 0
            final_total = 0
            for wid in range(start_w, end_w + 1):
                before = int(original_counts.get(wid, 0))
                after = int(final_counts.get(wid, 0))
                delta = after - before
                ratio = abs(delta) / max(before, 1)
                worst_ratio = max(worst_ratio, ratio)
                baseline_total += before
                final_total += after
                per_window.append({
                    "window_id": wid,
                    "baseline_events": before,
                    "final_events": after,
                    "delta": delta,
                    "relative_change": round(float(ratio), 8),
                })

            rec.baseline_events_in_window = int(baseline_total)
            rec.final_events_in_window = int(final_total)
            rec.net_event_change = int(rec.n_events_injected) - int(rec.n_baseline_events_removed)
            rec.volume_change_ratio = float(worst_ratio)
            rec.volume_preservation_success = bool(worst_ratio <= self.tolerance + 1e-12)
            params = dict(rec.severity_params or {})
            params["volume_audit_schema"] = "canonical_window_counts_v2"
            params["volume_preservation_tolerance"] = float(self.tolerance)
            params["per_window_volume_audit"] = per_window
            params["observed_window_net_change"] = int(final_total - baseline_total)
            rec.severity_params = params


def record_to_dict(record: InjectionRecord, injector: RealisticTemporalInjector | None = None) -> dict[str, Any]:
    if injector is not None:
        return injector.record_to_dict(record)
    result = record.to_dict()
    result["effective_rng_seed"] = getattr(record, "effective_rng_seed", record.seed)
    result["injector_version"] = RealisticTemporalInjector.injector_version
    return result

"""Bounded, report-only-by-default event-stream quality monitoring.

The monitor observes ingestion order before ReplayEngine sorts events. It measures
missing/invalid IDs or timestamps, duplicate/conflicting IDs, out-of-order and late
arrivals, and bounded-cache evictions. The default policies keep events, so existing
historical replay semantics are unchanged; dropping or raising must be explicitly
configured by the caller.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Any, Mapping


def timestamp_epoch(value: Any) -> float:
    """Convert datetime, epoch number, numeric string, or ISO timestamp to UTC epoch."""
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        epoch = dt.timestamp()
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        epoch = float(value)
    else:
        raw = str(value or "").strip()
        if not raw:
            raise ValueError("missing_timestamp")
        try:
            epoch = float(raw)
        except ValueError:
            try:
                dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("invalid_timestamp") from exc
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            epoch = dt.timestamp()
    if not math.isfinite(epoch):
        raise ValueError("nonfinite_timestamp")
    return epoch


def _get(row: Any, *names: str) -> Any:
    for name in names:
        if isinstance(row, Mapping) and name in row:
            return row.get(name)
        if hasattr(row, name):
            return getattr(row, name)
    return None


def _stable_fingerprint(row: Any, event_id: str, epoch: float) -> str:
    body = {
        "event_id": event_id,
        "timestamp_epoch": epoch,
        "source_node": _get(row, "source_node", "source", "src", "source_id"),
        "target_node": _get(row, "target_node", "target", "dst", "target_id"),
        "interaction_type": _get(row, "interaction_type", "type", "event_type"),
        "weight": _get(row, "weight"),
        "text": _get(row, "text", "content"),
        "hashtags": _get(row, "hashtags"),
        "entities": _get(row, "entities"),
        "sentiment": _get(row, "sentiment"),
        "metadata": _get(row, "metadata"),
    }
    raw = json.dumps(body, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class StreamQualityMonitor:
    """Observe event quality with bounded ID tracking.

    `duplicate_policy` and `late_policy` accept `keep`, `drop`, or `error`. Defaults
    are `keep`, preserving historical data while exposing quality diagnostics. A
    bounded ID cache cannot guarantee global deduplication after cache eviction; this
    limitation is explicitly reported in `snapshot()`.
    """

    POLICIES = {"keep", "drop", "error"}

    def __init__(
        self,
        *,
        max_seen_event_ids: int = 100_000,
        allowed_lateness_seconds: float = 0.0,
        duplicate_policy: str = "keep",
        late_policy: str = "keep",
        invalid_event_policy: str = "error",
    ) -> None:
        if int(max_seen_event_ids) < 1:
            raise ValueError("max_seen_event_ids must be at least 1")
        if not math.isfinite(float(allowed_lateness_seconds)) or float(allowed_lateness_seconds) < 0:
            raise ValueError("allowed_lateness_seconds must be a finite non-negative number")
        for name, value in (("duplicate_policy", duplicate_policy), ("late_policy", late_policy), ("invalid_event_policy", invalid_event_policy)):
            if value not in self.POLICIES:
                raise ValueError(f"{name} must be one of {sorted(self.POLICIES)}")
        self.max_seen_event_ids = int(max_seen_event_ids)
        self.allowed_lateness_seconds = float(allowed_lateness_seconds)
        self.duplicate_policy = duplicate_policy
        self.late_policy = late_policy
        self.invalid_event_policy = invalid_event_policy
        self.reset()

    def reset(self) -> None:
        self._seen: OrderedDict[str, str] = OrderedDict()
        self.max_event_epoch: float | None = None
        self.events_observed = 0
        self.events_accepted = 0
        self.events_dropped = 0
        self.invalid_events = 0
        self.duplicate_event_ids = 0
        self.conflicting_duplicate_ids = 0
        self.out_of_order_events = 0
        self.late_events = 0
        self.dropped_duplicate_events = 0
        self.dropped_late_events = 0
        self.evicted_event_ids = 0
        self._unique_ids_seen_total = 0

    def observe(self, row: Any) -> bool:
        """Observe one event and return whether the caller should process it."""
        self.events_observed += 1
        raw_id = _get(row, "event_id", "eventId", "id")
        event_id = str(raw_id).strip() if raw_id is not None else ""
        if event_id.lower() in {"", "nan", "nat", "none", "null", "<na>"}:
            event_id = ""
        raw_ts = _get(row, "timestamp", "time", "ts", "created_at")
        try:
            if not event_id:
                raise ValueError("missing_event_id")
            epoch = timestamp_epoch(raw_ts)
        except ValueError as exc:
            self.invalid_events += 1
            if self.invalid_event_policy == "error":
                raise ValueError(f"Invalid event at observed index {self.events_observed}: {exc}") from exc
            if self.invalid_event_policy == "drop":
                self.events_dropped += 1
                return False
            self.events_accepted += 1
            return True

        fingerprint = _stable_fingerprint(row, event_id, epoch)
        duplicate = event_id in self._seen
        if duplicate:
            self.duplicate_event_ids += 1
            if self._seen[event_id] != fingerprint:
                self.conflicting_duplicate_ids += 1
            self._seen.move_to_end(event_id)
        else:
            self._unique_ids_seen_total += 1
            self._seen[event_id] = fingerprint
            if len(self._seen) > self.max_seen_event_ids:
                self._seen.popitem(last=False)
                self.evicted_event_ids += 1

        previous_max = self.max_event_epoch
        out_of_order = previous_max is not None and epoch < previous_max
        late = previous_max is not None and epoch < previous_max - self.allowed_lateness_seconds
        if out_of_order:
            self.out_of_order_events += 1
        if late:
            self.late_events += 1
        if previous_max is None or epoch > previous_max:
            self.max_event_epoch = epoch

        if duplicate and self.duplicate_policy == "error":
            raise ValueError(f"Duplicate event_id encountered: {event_id}")
        if late and self.late_policy == "error":
            raise ValueError(f"Event {event_id} arrived behind the allowed-lateness watermark")
        drop_duplicate = duplicate and self.duplicate_policy == "drop"
        drop_late = late and self.late_policy == "drop"
        if drop_duplicate:
            self.dropped_duplicate_events += 1
        if drop_late:
            self.dropped_late_events += 1
        if drop_duplicate or drop_late:
            self.events_dropped += 1
            return False
        self.events_accepted += 1
        return True

    def snapshot(self) -> dict[str, Any]:
        watermark = None
        if self.max_event_epoch is not None:
            watermark = datetime.fromtimestamp(
                self.max_event_epoch - self.allowed_lateness_seconds, tz=timezone.utc
            ).isoformat()
        return {
            "schema_version": "stream_quality_monitor_v1",
            "status": "OBSERVED_WITH_WARNINGS" if (self.invalid_events or self.duplicate_event_ids or self.out_of_order_events or self.evicted_event_ids) else "OBSERVED_CLEAN",
            "events_observed": self.events_observed,
            "events_accepted": self.events_accepted,
            "events_dropped": self.events_dropped,
            "invalid_events": self.invalid_events,
            "duplicate_event_ids": self.duplicate_event_ids,
            "conflicting_duplicate_ids": self.conflicting_duplicate_ids,
            "out_of_order_events": self.out_of_order_events,
            "late_events": self.late_events,
            "dropped_duplicate_events": self.dropped_duplicate_events,
            "dropped_late_events": self.dropped_late_events,
            "unique_event_ids_seen_total": self._unique_ids_seen_total,
            "event_ids_in_bounded_cache": len(self._seen),
            "max_seen_event_ids": self.max_seen_event_ids,
            "evicted_event_ids": self.evicted_event_ids,
            "deduplication_is_globally_complete": self.evicted_event_ids == 0,
            "allowed_lateness_seconds": self.allowed_lateness_seconds,
            "watermark_utc": watermark,
            "policies": {
                "duplicate_policy": self.duplicate_policy,
                "late_policy": self.late_policy,
                "invalid_event_policy": self.invalid_event_policy,
            },
            "limitations": [
                "This is ingestion/replay quality telemetry, not an exactly-once delivery guarantee.",
                "After event-ID cache eviction, an older duplicate may no longer be recognized.",
                "Late-event counts describe arrival order; the historical replay queue subsequently sorts retained events by event time.",
            ],
        }

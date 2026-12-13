from datetime import datetime, timezone, timedelta

from app.core.schema import CanonicalEvent
from app.streaming.quality_monitor import StreamQualityMonitor
from app.streaming.observed_replay_engine import ObservedReplayEngine


def event(event_id, second, source="u1", target="u2"):
    return CanonicalEvent(
        event_id=event_id,
        timestamp=datetime.fromtimestamp(1_700_000_000 + second, tz=timezone.utc),
        source_node=source,
        target_node=target,
        interaction_type="reply",
    )


def test_monitor_counts_exact_and_conflicting_duplicate_ids():
    monitor = StreamQualityMonitor()
    assert monitor.observe(event("e1", 0))
    assert monitor.observe(event("e1", 0))
    assert monitor.observe(event("e1", 1, source="u9"))
    snapshot = monitor.snapshot()
    assert snapshot["events_observed"] == 3
    assert snapshot["duplicate_event_ids"] == 2
    assert snapshot["conflicting_duplicate_ids"] == 1
    assert snapshot["events_accepted"] == 3  # keep is the default


def test_monitor_counts_late_events_without_changing_default_acceptance():
    monitor = StreamQualityMonitor(allowed_lateness_seconds=5)
    assert monitor.observe(event("e1", 10))
    assert monitor.observe(event("e2", 4))
    snapshot = monitor.snapshot()
    assert snapshot["out_of_order_events"] == 1
    assert snapshot["late_events"] == 1
    assert snapshot["events_accepted"] == 2


def test_explicit_duplicate_and_late_drop_policies():
    duplicate_monitor = StreamQualityMonitor(duplicate_policy="drop")
    assert duplicate_monitor.observe(event("e1", 0)) is True
    assert duplicate_monitor.observe(event("e1", 0)) is False
    assert duplicate_monitor.snapshot()["dropped_duplicate_events"] == 1

    late_monitor = StreamQualityMonitor(allowed_lateness_seconds=0, late_policy="drop")
    assert late_monitor.observe(event("e1", 10)) is True
    assert late_monitor.observe(event("e2", 2)) is False
    assert late_monitor.snapshot()["dropped_late_events"] == 1


def test_bounded_id_cache_reports_when_global_dedup_is_not_guaranteed():
    monitor = StreamQualityMonitor(max_seen_event_ids=1)
    monitor.observe(event("e1", 0))
    monitor.observe(event("e2", 1))
    report = monitor.snapshot()
    assert report["evicted_event_ids"] == 1
    assert report["deduplication_is_globally_complete"] is False


def test_replay_engine_reports_ingestion_order_before_sorting_events():
    engine = ObservedReplayEngine({"window_minutes": 60, "integrity_monitor_enabled": True})
    events = [event("e2", 3600), event("e1", 0)]
    windows = list(engine.replay(iter(events)))
    assert [w.event_count for w in windows] == [1, 1]
    snapshot = engine.stats()["integrity_monitor"]
    assert snapshot["events_observed"] == 2
    assert snapshot["out_of_order_events"] == 1
    assert snapshot["events_accepted"] == 2


def test_monitor_disabled_is_explicit_in_replay_stats():
    engine = ObservedReplayEngine({"window_minutes": 60, "integrity_monitor_enabled": False})
    list(engine.replay(iter([event("e1", 0)])))
    assert engine.stats()["integrity_monitor"]["status"] == "DISABLED"


def test_missing_or_nan_event_id_is_reported_as_invalid():
    monitor = StreamQualityMonitor(invalid_event_policy="drop")
    row = {"event_id": float("nan"), "timestamp": 1_700_000_000, "source_node": "a", "target_node": "b"}
    assert monitor.observe(row) is False
    assert monitor.snapshot()["invalid_events"] == 1
    assert monitor.snapshot()["events_dropped"] == 1

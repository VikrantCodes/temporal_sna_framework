from __future__ import annotations
from collections import Counter
from datetime import datetime, timedelta, timezone

from app.core.schema import CanonicalEvent
from experiments.injector import InjectionSpec
from experiments.realistic_injector import RealisticTemporalInjector


def timeline(n_windows: int = 80, events_per_window: int = 80):
    # Deliberately unaligned first timestamp proves the injector uses the same
    # epoch-aligned 15-minute clock as ReplayEngine, not first_event + duration.
    anchor = datetime(2020, 1, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    for wid in range(n_windows):
        for i in range(events_per_window):
            # Nodes first appearing after window 20 must not be available to an
            # injection targeted before that window.
            pool = [f"u{x}" for x in range(12)] if wid < 20 else [f"u{x}" for x in range(12)] + [f"future{x}" for x in range(12)]
            src = pool[(i * 7 + wid) % len(pool)]
            tgt = pool[(i * 11 + wid + 1) % len(pool)]
            if src == tgt:
                tgt = pool[(pool.index(tgt) + 1) % len(pool)]
            offset = 420 + (i * 97) % 400 if wid == 0 else (i * 97) % 890
            rows.append(CanonicalEvent(
                event_id=f"base-{wid}-{i}",
                timestamp=anchor + timedelta(minutes=15 * wid, seconds=offset),
                source_node=src,
                target_node=tgt,
                interaction_type="retweet" if i % 3 else "reply",
                weight=1.0,
                metadata={"dataset": "test"},
            ))
    return sorted(rows, key=lambda e: e.timestamp)


def test_injector_is_repeatable_and_uses_only_previously_seen_nodes():
    events = timeline()
    specs = [InjectionSpec("NODE_ACTIVITY_BURST", target_window=15, severity="low", seed=701)]
    a, ra = RealisticTemporalInjector(15, 3, seed=44).inject(events, specs)
    b, rb = RealisticTemporalInjector(15, 3, seed=44).inject(events, specs)
    assert [e.event_id for e in a] == [e.event_id for e in b]
    assert ra[0].injection_id == rb[0].injection_id
    assert ra[0].effective_rng_seed == rb[0].effective_rng_seed
    historical = {e.source_node for e in events if e.timestamp < datetime(2020, 1, 1, 3, 45, tzinfo=timezone.utc)}
    historical |= {e.target_node for e in events if e.timestamp < datetime(2020, 1, 1, 3, 45, tzinfo=timezone.utc)}
    synthetic = [e for e in a if e.metadata.get("synthetic")]
    assert synthetic
    assert all(e.source_node in historical and e.target_node in historical for e in synthetic)
    assert all(e.interaction_type in {"retweet", "reply"} for e in synthetic)


def test_injector_aligns_generated_events_to_replay_windows():
    events = timeline()
    out, records = RealisticTemporalInjector(15, 3, seed=44).inject(
        events,
        [InjectionSpec("EDGE_BURST", target_window=15, severity="low", seed=701)],
    )
    synthetic = [e for e in out if e.metadata.get("synthetic")]
    assert synthetic
    expected_start = datetime(2020, 1, 1, 3, 45, tzinfo=timezone.utc)
    expected_end = expected_start + timedelta(minutes=15)
    assert all(expected_start <= e.timestamp < expected_end for e in synthetic)
    assert records[0].start_time == expected_start.isoformat()


def test_volume_preservation_replaces_events_in_the_same_window():
    events = timeline(events_per_window=100)
    out, records = RealisticTemporalInjector(15, 3, seed=44, volume_preservation_tolerance=0.01).inject(
        events,
        [InjectionSpec("NODE_ACTIVITY_BURST", target_window=15, severity="low", preserve_volume=True, seed=701)],
    )
    rec = records[0]
    start = datetime.fromisoformat(rec.start_time)
    end = datetime.fromisoformat(rec.end_time)
    before = sum(start <= e.timestamp < end for e in events)
    after = sum(start <= e.timestamp < end for e in out)
    assert before == after
    assert rec.n_events_injected == rec.n_baseline_events_removed
    assert rec.volume_preservation_success is True
    assert rec.volume_change_ratio == 0.0


def test_sparsify_removes_actual_existing_edges():
    events = timeline(events_per_window=100)
    out, records = RealisticTemporalInjector(15, 3, seed=44).inject(
        events,
        [InjectionSpec("COMMUNITY_PERTURBATION", target_window=15, severity="low", mode="sparsify", seed=701)],
    )
    rec = records[0]
    assert rec.mode == "sparsify"
    assert rec.n_baseline_events_removed > 0
    assert rec.n_events_injected == 0
    assert len(out) < len(events)
    assert rec.severity_params["actual_removed_edges"] > 0


def test_fragmentation_removes_cross_partition_edges_and_volume_preserved_variant_rewires():
    events = timeline(events_per_window=100)
    ordinary, records = RealisticTemporalInjector(15, 3, seed=44).inject(
        events,
        [InjectionSpec("NETWORK_STRUCTURAL_CHANGE", target_window=15, severity="low", mode="fragmentation", seed=701)],
    )
    assert records[0].n_baseline_events_removed > 0
    assert records[0].n_events_injected == 0
    assert len(ordinary) < len(events)

    balanced, balanced_records = RealisticTemporalInjector(15, 3, seed=44).inject(
        events,
        [InjectionSpec("NETWORK_STRUCTURAL_CHANGE", target_window=15, severity="low", mode="fragmentation", preserve_volume=True, seed=701)],
    )
    rec = balanced_records[0]
    assert rec.n_events_injected == rec.n_baseline_events_removed
    assert len(balanced) == len(events)
    assert rec.volume_preservation_success is True


def test_injection_record_serialization_includes_effective_seed_and_version():
    _, records = RealisticTemporalInjector(15, 3, seed=44).inject(
        timeline(),
        [InjectionSpec("EDGE_BURST", target_window=15, severity="low", seed=701)],
    )
    data = RealisticTemporalInjector(15, 3, seed=44).record_to_dict(records[0])
    assert data["effective_rng_seed"] == records[0].effective_rng_seed
    assert data["injector_version"] == "realistic_temporal_v3"

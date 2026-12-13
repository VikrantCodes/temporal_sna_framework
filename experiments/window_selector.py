"""
Window Selector
===============
Scans the event stream and returns window indices with sufficient
baseline event density for volume-preserving injections.

Rationale:
    Higgs data is extremely bursty. Some windows have thousands of events,
    most have <50. To achieve volume preservation, we must target windows
    where enough baseline events exist to allow equivalent removal.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

from app.core.schema import CanonicalEvent


def scan_window_density(
    events: list[CanonicalEvent],
    window_minutes: int,
    warmup_windows: int,
) -> dict[int, int]:
    """Returns {window_index: event_count} for windows after warmup."""
    if not events:
        return {}

    events = sorted(events, key=lambda e: e.timestamp)
    stream_start = events[0].timestamp
    counts: dict[int, int] = defaultdict(int)

    for e in events:
        delta_min = (e.timestamp - stream_start).total_seconds() / 60.0
        w = int(delta_min // window_minutes)
        counts[w] += 1

    # Exclude warmup
    return {w: c for w, c in counts.items() if w > warmup_windows + 2}


def select_dense_windows(
    events: list[CanonicalEvent],
    window_minutes: int,
    warmup_windows: int,
    n_windows: int,
    min_baseline_events: int = 200,
    min_spacing: int = 5,
) -> list[int]:
    """
    Returns up to n_windows indices with high density, spaced out to avoid overlap.

    Args:
        min_baseline_events: minimum events required for VP feasibility
        min_spacing: minimum window gap between selected windows
    """
    counts = scan_window_density(events, window_minutes, warmup_windows)
    if not counts:
        return []

    # Filter candidates
    candidates = [
        (w, c) for w, c in counts.items() if c >= min_baseline_events
    ]

    if not candidates:
        # Fallback: return the densest windows regardless
        candidates = sorted(counts.items(), key=lambda x: -x[1])[:n_windows]
        return sorted([w for w, _ in candidates])

    # Sort by density descending, greedily pick with spacing constraint
    candidates.sort(key=lambda x: -x[1])
    picked: list[int] = []
    for w, _ in candidates:
        if all(abs(w - p) >= min_spacing for p in picked):
            picked.append(w)
            if len(picked) >= n_windows:
                break

    return sorted(picked)
"""
Event Validators
================
Reusable validation functions for CanonicalEvent objects.
"""

from __future__ import annotations

from datetime import datetime
from app.core.schema import CanonicalEvent, INTERACTION_TYPES


def is_valid_timestamp(ts: datetime) -> bool:
    """Reject obvious bad timestamps (before 2000 or in the future)."""
    if ts.year < 2000:
        return False
    if ts.year > 2100:
        return False
    return True


def is_self_loop(event: CanonicalEvent) -> bool:
    """True if source == target."""
    return event.source_node == event.target_node


def is_valid_interaction(event: CanonicalEvent) -> bool:
    """Check interaction type is in the allowed set."""
    return event.interaction_type in INTERACTION_TYPES


def validate_event(event: CanonicalEvent, allow_self_loops: bool = False) -> tuple[bool, str]:
    """
    Full validation. Returns (is_valid, reason_if_invalid).
    """
    if not is_valid_timestamp(event.timestamp):
        return False, f"invalid timestamp: {event.timestamp}"

    if not allow_self_loops and is_self_loop(event):
        return False, "self-loop not allowed"

    if not is_valid_interaction(event):
        return False, f"unknown interaction type: {event.interaction_type}"

    if event.weight < 0:
        return False, f"negative weight: {event.weight}"

    return True, ""
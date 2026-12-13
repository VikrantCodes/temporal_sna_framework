"""
Canonical Event Schema
======================
Every input source (CSV, JSON, API) must be converted into this format.
The rest of the framework ONLY understands CanonicalEvent objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Any


@dataclass(slots=True)
class CanonicalEvent:
    """
    The universal event format for the entire framework.

    Required fields:
        event_id         : unique identifier for this event
        timestamp        : when the event occurred
        source_node      : who initiated the interaction
        target_node      : who received the interaction
        interaction_type : what kind of interaction (mention/reply/retweet/follow)

    Optional fields:
        weight           : edge weight (default 1.0)
        text             : raw text content (if available)
        hashtags         : list of hashtags (if available)
        entities         : extracted named entities (if available)
        sentiment        : sentiment score (if available)
        metadata         : any additional dataset-specific info
    """

    # --- Required ---
    event_id: str
    timestamp: datetime
    source_node: str
    target_node: str
    interaction_type: str

    # --- Optional ---
    weight: float = 1.0
    text: Optional[str] = None
    hashtags: Optional[list[str]] = None
    entities: Optional[list[str]] = None
    sentiment: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Basic sanity checks on construction."""
        if not self.event_id:
            raise ValueError("event_id cannot be empty")
        if not self.source_node:
            raise ValueError("source_node cannot be empty")
        if not self.target_node:
            raise ValueError("target_node cannot be empty")
        if self.weight < 0:
            raise ValueError("weight cannot be negative")
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime object")

    def to_dict(self) -> dict[str, Any]:
        """Serialize for logging/storage."""
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp.isoformat(),
            "source_node": self.source_node,
            "target_node": self.target_node,
            "interaction_type": self.interaction_type,
            "weight": self.weight,
            "text": self.text,
            "hashtags": self.hashtags,
            "entities": self.entities,
            "sentiment": self.sentiment,
            "metadata": self.metadata,
        }


# --- Allowed interaction types across the framework ---
INTERACTION_TYPES = {
    "mention",
    "reply",
    "retweet",
    "follow",
    "like",
    "share",
    "message",
    "unknown",
}
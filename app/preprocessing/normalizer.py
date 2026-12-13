"""
Event Normalizer
================
Normalizes node IDs, interaction types, and ensures UTC timestamps.

Preserves:
    - Original timestamp value
    - Original node ID (stored in metadata as 'original_source')
"""

from __future__ import annotations

import logging
from datetime import timezone
from typing import Iterator

from app.core.schema import CanonicalEvent, INTERACTION_TYPES

logger = logging.getLogger(__name__)


INTERACTION_ALIASES = {
    # retweet variants
    "rt": "retweet",
    "retweet": "retweet",
    "repost": "retweet",
    # reply variants
    "re": "reply",
    "reply": "reply",
    "response": "reply",
    # mention variants
    "mt": "mention",
    "mention": "mention",
    "tag": "mention",
    # follow
    "follow": "follow",
    "fo": "follow",
    # like
    "like": "like",
    "fav": "like",
    "favorite": "like",
}


class EventNormalizer:
    """
    Normalizes events before they enter the replay engine.

    Config:
        lowercase_nodes : bool (default True)
        strip_whitespace: bool (default True)
    """

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.lowercase_nodes = config.get("lowercase_nodes", True)
        self.strip_whitespace = config.get("strip_whitespace", True)

    def normalize(self, events: Iterator[CanonicalEvent]) -> Iterator[CanonicalEvent]:
        for event in events:
            # --- normalize nodes ---
            original_src = event.source_node
            original_tgt = event.target_node

            src = str(event.source_node)
            tgt = str(event.target_node)

            if self.strip_whitespace:
                src = src.strip()
                tgt = tgt.strip()
            if self.lowercase_nodes:
                src = src.lower()
                tgt = tgt.lower()

            event.source_node = src
            event.target_node = tgt

            # --- normalize interaction type ---
            itype = str(event.interaction_type).strip().lower()
            itype = INTERACTION_ALIASES.get(itype, itype)

            if itype not in INTERACTION_TYPES:
                logger.debug(
                    f"Unknown interaction type '{itype}', mapping to 'unknown'"
                )
                itype = "unknown"

            event.interaction_type = itype

            # --- ensure UTC timestamp ---
            if event.timestamp.tzinfo is None:
                event.timestamp = event.timestamp.replace(tzinfo=timezone.utc)
            else:
                event.timestamp = event.timestamp.astimezone(timezone.utc)

            # --- preserve original in metadata (only once) ---
            if "original_source" not in event.metadata:
                event.metadata["original_source"] = original_src
                event.metadata["original_target"] = original_tgt

            yield event
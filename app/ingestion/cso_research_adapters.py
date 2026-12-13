"""CSO-specific adapter registration with compatibility isolation.

This module deliberately does not import or replace a project's existing
``app.ingestion.college_msg_adapter``. It registers a small, independent
SNAP edge-list adapter that satisfies DatasetAdapter's documented contract.
"""
from __future__ import annotations

import gzip
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Any

from app.ingestion import ADAPTER_REGISTRY
from app.ingestion.base_adapter import DatasetAdapter
from app.ingestion.generic_adapter import GenericTabularAdapter
from app.ingestion.validators import validate_event
from app.core.schema import CanonicalEvent

logger = logging.getLogger(__name__)


class CollegeMsgResearchAdapter(DatasetAdapter):
    """Read SNAP CollegeMsg whitespace records without mutating existing adapters."""

    def __init__(self, config: dict):
        super().__init__(config)
        if not config.get("file_path"):
            raise ValueError("CollegeMsgResearchAdapter requires config['file_path']")
        self.file_path = Path(config["file_path"])
        self.timestamp_unit = str(config.get("timestamp_unit", "auto")).lower()
        self.max_events = config.get("max_events")
        self._events: list[CanonicalEvent] = []
        self._skipped = 0

    def _open(self):
        if self.file_path.suffix.lower() == ".gz":
            return gzip.open(self.file_path, "rt", encoding="utf-8", errors="replace")
        return self.file_path.open("r", encoding="utf-8", errors="replace")

    def _timestamp(self, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        text = str(value).strip()
        try:
            numeric = float(text)
        except (TypeError, ValueError):
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        unit = self.timestamp_unit
        if unit == "auto":
            unit = "ms" if abs(numeric) >= 1e12 else "s"
        if unit not in {"s", "ms"}:
            raise ValueError("timestamp_unit must be 's', 'ms', or 'auto'")
        return datetime.fromtimestamp(numeric / (1000.0 if unit == "ms" else 1.0), tz=timezone.utc)

    def normalize(self, raw_record: dict) -> CanonicalEvent:
        source = str(raw_record.get("source", raw_record.get("src", ""))).strip()
        target = str(raw_record.get("target", raw_record.get("dst", ""))).strip()
        timestamp = self._timestamp(raw_record.get("timestamp", raw_record.get("ts")))
        if not source or not target:
            raise ValueError("CollegeMsg row requires source and target")
        row_id = raw_record.get("line_number", raw_record.get("event_id", raw_record.get("id", "")))
        stable = f"college_msg|{row_id}|{source}|{target}|{timestamp.timestamp():.6f}"
        event_id = hashlib.sha1(stable.encode("utf-8")).hexdigest()[:16]
        return CanonicalEvent(
            event_id=event_id,
            timestamp=timestamp,
            source_node=source,
            target_node=target,
            interaction_type=str(raw_record.get("interaction_type", "message") or "message").lower(),
            weight=float(raw_record.get("weight", 1.0) or 1.0),
            metadata={"dataset": "college_msg_public", "source_row": row_id},
        )

    def load(self) -> None:
        if self._loaded:
            return
        if not self.file_path.is_file():
            raise FileNotFoundError(f"CollegeMsg dataset not found: {self.file_path}")
        with self._open() as stream:
            for line_number, line in enumerate(stream, 1):
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "%")):
                    continue
                parts = stripped.split()
                if len(parts) < 3:
                    self._skipped += 1
                    continue
                try:
                    event = self.normalize({
                        "source": parts[0], "target": parts[1], "timestamp": parts[2],
                        "line_number": line_number,
                    })
                    valid, reason = validate_event(event)
                    if not valid:
                        raise ValueError(reason)
                    self._events.append(event)
                except Exception as exc:
                    self._skipped += 1
                    logger.debug("Skipping CollegeMsg row %s: %s", line_number, exc)
                if self.max_events is not None and len(self._events) >= int(self.max_events):
                    break
        self._events.sort(key=lambda event: (event.timestamp, event.event_id))
        self._loaded = True
        if not self._events:
            raise ValueError(f"No valid CollegeMsg events; skipped={self._skipped}")

    def iter_events(self) -> Iterator[CanonicalEvent]:
        if not self._loaded:
            self.load()
        yield from self._events

    def stats(self) -> dict:
        if not self._loaded:
            self.load()
        return {
            "total": len(self._events),
            "skipped": self._skipped,
            "dataset": "college_msg_public",
            "start": self._events[0].timestamp.isoformat() if self._events else None,
            "end": self._events[-1].timestamp.isoformat() if self._events else None,
        }


def register_research_adapters() -> dict[str, str]:
    """Register CSO adapter aliases while preserving the project's old adapter."""
    ADAPTER_REGISTRY.update({
        "college_msg_public": CollegeMsgResearchAdapter,
        "college_msg": CollegeMsgResearchAdapter,
        "generic_tabular": GenericTabularAdapter,
        "csv": GenericTabularAdapter,
    })
    return {name: cls.__name__ for name, cls in ADAPTER_REGISTRY.items()}

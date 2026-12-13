"""Adapter for the public SNAP CollegeMsg temporal interaction dataset.

Source rows have the form ``SRC DST UNIX_TIMESTAMP``. Each physical source row
gets its own stable event ID, so repeated messages with identical endpoints and
second-level timestamps are not collapsed into one event by the canonical
cleaner's event-ID deduplication.
"""
from __future__ import annotations

import gzip
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, TextIO

from app.core.schema import CanonicalEvent
from app.ingestion.base_adapter import DatasetAdapter
from app.ingestion.validators import validate_event

logger = logging.getLogger(__name__)


class CollegeMsgTemporalAdapter(DatasetAdapter):
    """Load and chronologically sort public CollegeMsg (SRC DST UNIXTS) rows."""

    def __init__(self, config: dict):
        super().__init__(config)
        self.file_path = Path(config.get("file_path", "data/public/CollegeMsg.txt.gz"))
        self.dataset_name = str(config.get("name", "college_msg_public"))
        self.allow_self_loops = bool(config.get("allow_self_loops", False))
        self._events: list[CanonicalEvent] = []
        self._skipped = 0
        self._source_rows = 0

    def _open_text(self) -> TextIO:
        if self.file_path.suffix.lower() == ".gz":
            return gzip.open(self.file_path, "rt", encoding="utf-8", errors="replace")  # type: ignore[return-value]
        return self.file_path.open("r", encoding="utf-8", errors="replace")  # type: ignore[return-value]

    def load(self) -> None:
        if self._loaded:
            return
        if not self.file_path.is_file():
            raise FileNotFoundError(
                f"CollegeMsg source file not found: {self.file_path}. "
                "Run scripts/run_public_dataset_realtime_simulation.py to download it."
            )
        events: list[CanonicalEvent] = []
        skipped = 0
        source_rows = 0
        with self._open_text() as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                source_rows += 1
                parts = line.split()
                if len(parts) != 3:
                    skipped += 1
                    continue
                try:
                    event = self.normalize({
                        "source": parts[0],
                        "target": parts[1],
                        "timestamp": parts[2],
                        "line_number": line_number,
                    })
                    ok, reason = validate_event(event, allow_self_loops=self.allow_self_loops)
                    if not ok:
                        raise ValueError(reason)
                except (ValueError, TypeError, OverflowError, OSError) as exc:
                    logger.debug("[CollegeMsgAdapter] line %d skipped: %s", line_number, exc)
                    skipped += 1
                    continue
                events.append(event)
        events.sort(key=lambda event: (event.timestamp, event.metadata.get("source_line", 0)))
        if not events:
            raise ValueError(f"No valid CollegeMsg events found in {self.file_path}")
        self._events = events
        self._skipped = skipped
        self._source_rows = source_rows
        self._loaded = True
        logger.info(
            "[CollegeMsgAdapter] Loaded %d events (%d skipped from %d data rows)",
            len(events), skipped, source_rows,
        )

    def normalize(self, raw_record: dict) -> CanonicalEvent:
        source = str(raw_record["source"]).strip()
        target = str(raw_record["target"]).strip()
        raw_ts = str(raw_record["timestamp"]).strip()
        timestamp_s = int(raw_ts)
        timestamp = datetime.fromtimestamp(timestamp_s, tz=timezone.utc)
        line_number = int(raw_record.get("line_number", 0))
        # Include original line number in the event ID to preserve repeated events.
        event_id = hashlib.sha256(
            f"{self.dataset_name}|{line_number}|{source}|{target}|{timestamp_s}".encode("utf-8")
        ).hexdigest()[:24]
        return CanonicalEvent(
            event_id=event_id,
            timestamp=timestamp,
            source_node=source,
            target_node=target,
            interaction_type="message",
            weight=1.0,
            metadata={
                "dataset": self.dataset_name,
                "source_line": line_number,
                "source_timestamp_unix_seconds": timestamp_s,
                "source_format": "SNAP SRC DST UNIXTS",
                "label_provenance": "no native anomaly labels; injected labels only in controlled benchmark mode",
            },
        )

    def iter_events(self) -> Iterator[CanonicalEvent]:
        if not self._loaded:
            self.load()
        yield from self._events

    def stats(self) -> dict:
        if not self._loaded:
            self.load()
        if not self._events:
            return {"total": 0, "source_rows": self._source_rows, "skipped": self._skipped}
        return {
            "dataset": self.dataset_name,
            "source_file": str(self.file_path),
            "format": "SNAP CollegeMsg: SRC DST UNIXTS",
            "source_rows": int(self._source_rows),
            "total": int(len(self._events)),
            "skipped": int(self._skipped),
            "start": self._events[0].timestamp.isoformat(),
            "end": self._events[-1].timestamp.isoformat(),
            "timespan_seconds": float((self._events[-1].timestamp - self._events[0].timestamp).total_seconds()),
            "unique_sources": len({event.source_node for event in self._events}),
            "unique_targets": len({event.target_node for event in self._events}),
            "unique_nodes": len({event.source_node for event in self._events} | {event.target_node for event in self._events}),
            "self_loops_in_source": sum(event.source_node == event.target_node for event in self._events),
            "native_anomaly_labels_available": False,
            "uses_synthetic_labels_only_when_benchmark_enabled": True,
        }

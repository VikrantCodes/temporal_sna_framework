"""
Higgs Twitter Dataset Adapter
=============================
Supports both full load and reproducible SAMPLE mode.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.core.schema import CanonicalEvent
from app.ingestion.base_adapter import DatasetAdapter
from app.ingestion.validators import validate_event

logger = logging.getLogger(__name__)


INTERACTION_MAP = {
    "RT": "retweet",
    "RE": "reply",
    "MT": "mention",
}


class HiggsAdapter(DatasetAdapter):
    """Adapter for the Higgs Twitter temporal interaction dataset."""

    def __init__(self, config: dict):
        super().__init__(config)
        self.file_path = Path(config["file_path"])

        # NEW: sample mode
        self.mode = str(config.get("mode", "full")).lower()
        sample_cfg = config.get("sample", {}) or {}
        self.sample_max_events = sample_cfg.get("max_events")
        self.sample_strategy = str(
            sample_cfg.get("strategy", "chronological_head")
        ).lower()
        self.sample_prefetch_multiplier = int(
            sample_cfg.get("prefetch_multiplier", 20)
        )
        self.sample_seed = int(sample_cfg.get("seed", 42))

        if self.mode != "sample":
            self.sample_max_events = None

        self._events: list[CanonicalEvent] = []
        self._skipped = 0

    # ---------------------------------------------------------------
    def load(self) -> None:
        if self._loaded:
            return

        if not self.file_path.exists():
            raise FileNotFoundError(f"Higgs dataset not found: {self.file_path}")

        logger.info(
            f"[HiggsAdapter] Loading {self.file_path} "
            f"(mode={self.mode}, sample_max_events={self.sample_max_events})"
        )
        self._events = []

        # Determine early-stop line limit
        if self.sample_max_events:
            max_lines = self.sample_max_events * self.sample_prefetch_multiplier
        else:
            max_lines = None

        with self.file_path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if max_lines is not None and line_number > max_lines:
                    break

                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) != 4:
                    self._skipped += 1
                    continue

                source, target, ts_str, code = parts

                try:
                    event = self.normalize({
                        "source": source,
                        "target": target,
                        "timestamp": ts_str,
                        "code": code,
                        "line_number": line_number,
                    })
                except Exception as e:
                    logger.debug(f"[HiggsAdapter] Line {line_number}: {e}")
                    self._skipped += 1
                    continue

                is_valid, reason = validate_event(event)
                if not is_valid:
                    logger.debug(f"[HiggsAdapter] Line {line_number}: {reason}")
                    self._skipped += 1
                    continue

                self._events.append(event)

        # Sort chronologically
        self._events.sort(key=lambda e: e.timestamp)

        # Apply sample truncation (post-sort for chronological correctness)
        if self.sample_max_events and len(self._events) > self.sample_max_events:
            self._events = self._events[: self.sample_max_events]

        self._loaded = True
        logger.info(
            f"[HiggsAdapter] Loaded {len(self._events)} events "
            f"({self._skipped} skipped) — mode={self.mode}"
        )

    # ---------------------------------------------------------------
    def normalize(self, raw_record: dict) -> CanonicalEvent:
        source = str(raw_record["source"]).strip()
        target = str(raw_record["target"]).strip()
        code = str(raw_record["code"]).strip().upper()
        ts_str = str(raw_record["timestamp"]).strip()

        try:
            ts = datetime.fromtimestamp(int(ts_str), tz=timezone.utc)
        except (ValueError, OverflowError) as e:
            raise ValueError(f"bad timestamp '{ts_str}': {e}")

        interaction_type = INTERACTION_MAP.get(code, "unknown")

        event_id = hashlib.sha1(
            f"higgs|{source}|{target}|{ts_str}|{code}".encode()
        ).hexdigest()[:16]

        return CanonicalEvent(
            event_id=event_id,
            timestamp=ts,
            source_node=source,
            target_node=target,
            interaction_type=interaction_type,
            weight=1.0,
            metadata={
                "dataset": "higgs",
                "raw_code": code,
                "line_number": raw_record.get("line_number"),
            },
        )

    # ---------------------------------------------------------------
    def iter_events(self) -> Iterator[CanonicalEvent]:
        if not self._loaded:
            self.load()
        yield from self._events

    # ---------------------------------------------------------------
    def stats(self) -> dict:
        if not self._loaded:
            self.load()
        if not self._events:
            return {"total": 0}

        types = {}
        for e in self._events:
            types[e.interaction_type] = types.get(e.interaction_type, 0) + 1

        return {
            "total": len(self._events),
            "skipped": self._skipped,
            "mode": self.mode,
            "sample_max_events": self.sample_max_events,
            "start": self._events[0].timestamp.isoformat(),
            "end": self._events[-1].timestamp.isoformat(),
            "interaction_types": types,
            "unique_sources": len({e.source_node for e in self._events}),
            "unique_targets": len({e.target_node for e in self._events}),
        }
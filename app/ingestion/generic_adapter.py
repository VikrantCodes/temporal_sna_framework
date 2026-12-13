"""Dataset-independent CSV/JSONL/Parquet temporal edge-list adapter."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.core.schema import CanonicalEvent
from app.ingestion.base_adapter import DatasetAdapter
from app.ingestion.validators import validate_event


class GenericTabularAdapter(DatasetAdapter):
    """Convert common tabular temporal interaction data into CanonicalEvent."""

    def __init__(self, config: dict):
        super().__init__(config)
        self.file_path = Path(config["file_path"])
        self.format = str(config.get("format", self.file_path.suffix.lstrip(".") or "csv")).lower()
        self.source_column = str(config.get("source_column", "source"))
        self.target_column = str(config.get("target_column", "target"))
        self.timestamp_column = str(config.get("timestamp_column", "timestamp"))
        self.interaction_type_column = config.get("interaction_type_column")
        self.weight_column = config.get("weight_column")
        self.timestamp_unit = config.get("timestamp_unit", "auto")
        self._events: list[CanonicalEvent] = []
        self._skipped = 0

    def load(self) -> None:
        if self._loaded:
            return
        if not self.file_path.exists():
            raise FileNotFoundError(self.file_path)

        records = self._records()
        for row_no, row in enumerate(records, start=1):
            try:
                event = self.normalize(row)
                ok, reason = validate_event(event)
                # Generic datasets often have relation labels unknown to the
                # social-network vocabulary. Treat them as valid by default;
                # callers can opt into the stricter canonical interaction set.
                if not ok and reason.startswith("unknown interaction type") and not self.config.get("strict_interaction_types", False):
                    ok = True
                if not ok:
                    raise ValueError(reason)
                self._events.append(event)
            except Exception:
                self._skipped += 1
        self._events.sort(key=lambda e: e.timestamp)
        self._loaded = True

    def _records(self):
        fmt = self.format
        if fmt in {"csv", "tsv"}:
            import pandas as pd
            sep = "\t" if fmt == "tsv" else ","
            df = pd.read_csv(self.file_path, sep=sep)
            yield from df.to_dict(orient="records")
            return
        if fmt in {"jsonl", "ndjson"}:
            with self.file_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
            return
        if fmt == "parquet":
            import pandas as pd
            df = pd.read_parquet(self.file_path)
            yield from df.to_dict(orient="records")
            return
        raise ValueError(f"Unsupported tabular format: {fmt}")

    def _parse_timestamp(self, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        if isinstance(value, (int, float)):
            val = float(value)
            unit = self.timestamp_unit
            if unit == "auto":
                unit = "ms" if abs(val) > 1e12 else "s"
            return datetime.fromtimestamp(val / 1000.0 if unit == "ms" else val, tz=timezone.utc)
        text = str(value).strip()
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return self._parse_timestamp(float(text))

    def normalize(self, raw_record: dict) -> CanonicalEvent:
        source = str(raw_record[self.source_column]).strip()
        target = str(raw_record[self.target_column]).strip()
        ts = self._parse_timestamp(raw_record[self.timestamp_column])
        interaction_type = (
            str(raw_record[self.interaction_type_column]).strip().lower()
            if self.interaction_type_column and raw_record.get(self.interaction_type_column) is not None
            else "unknown"
        )
        weight = float(raw_record[self.weight_column]) if self.weight_column and raw_record.get(self.weight_column) is not None else 1.0
        payload = f"generic|{source}|{target}|{ts.isoformat()}|{interaction_type}|{weight}"
        event_id = hashlib.sha1(payload.encode()).hexdigest()[:16]
        metadata = {"dataset": self.config.get("name", "generic")}
        return CanonicalEvent(
            event_id=event_id,
            timestamp=ts,
            source_node=source,
            target_node=target,
            interaction_type=interaction_type,
            weight=weight,
            text=raw_record.get(self.config.get("text_column")) if self.config.get("text_column") else None,
            metadata=metadata,
        )

    def iter_events(self) -> Iterator[CanonicalEvent]:
        if not self._loaded:
            self.load()
        yield from self._events

    def stats(self) -> dict:
        if not self._loaded:
            self.load()
        if not self._events:
            return {"total": 0, "skipped": self._skipped}
        return {
            "total": len(self._events),
            "skipped": self._skipped,
            "start": self._events[0].timestamp.isoformat(),
            "end": self._events[-1].timestamp.isoformat(),
            "unique_sources": len({e.source_node for e in self._events}),
            "unique_targets": len({e.target_node for e in self._events}),
        }

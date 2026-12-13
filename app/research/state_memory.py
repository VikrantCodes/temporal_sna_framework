"""Append-only, research-only memory for decisions and verified outcomes.

This deliberately does not use the production SQLite database. If a path is
provided, each record is appended to a JSONL file under the research artifact
root by the caller. No automatic learning or label leakage happens here.
"""
from __future__ import annotations

import json
from pathlib import Path
from threading import RLock
from typing import Any, Mapping

from app.research.state import _finite_tree


class StateMemory:
    def __init__(self, path: str | Path | None = None, *, max_records: int = 10000):
        self.path = Path(path) if path is not None else None
        self.max_records = max(1, int(max_records))
        self._records: list[dict[str, Any]] = []
        self._lock = RLock()
        if self.path is not None and self.path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        assert self.path is not None
        loaded: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid memory JSONL at line {line_no}: {exc}") from exc
                if isinstance(record, dict):
                    loaded.append(record)
        self._records = loaded[-self.max_records:]

    def record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        item = _finite_tree(dict(record))
        if not isinstance(item, dict):
            raise TypeError("memory record must serialize to a mapping")
        if "window_id" not in item:
            raise ValueError("memory record requires window_id")
        with self._lock:
            self._records.append(item)
            self._records = self._records[-self.max_records:]
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # Append-only on disk; no baseline database is touched.
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
        return dict(item)

    def recent(self, *, limit: int = 10, before_window_id: int | None = None) -> list[dict[str, Any]]:
        count = max(0, int(limit))
        with self._lock:
            rows = [r for r in self._records if before_window_id is None or int(r.get("window_id", -1)) < before_window_id]
            return [dict(r) for r in rows[-count:]] if count else []

    def action_statistics(self) -> dict[str, dict[str, float | int]]:
        """Return descriptive action outcome stats, without interpreting labels."""
        grouped: dict[str, list[dict[str, Any]]] = {}
        with self._lock:
            rows = list(self._records)
        for row in rows:
            action = row.get("action")
            reduction = row.get("reduction_ratio")
            if not action or reduction is None:
                continue
            try:
                value = float(reduction)
            except (TypeError, ValueError):
                continue
            if value != value or abs(value) == float("inf"):
                continue
            grouped.setdefault(str(action), []).append({"reduction_ratio": value, "accepted": row.get("accepted")})
        result = {}
        for action, values in sorted(grouped.items()):
            reductions = [v["reduction_ratio"] for v in values]
            acceptance = [v["accepted"] for v in values if isinstance(v["accepted"], bool)]
            result[action] = {
                "n": len(reductions),
                "mean_reduction_ratio": sum(reductions) / len(reductions),
                "accepted_rate": sum(acceptance) / len(acceptance) if acceptance else float("nan"),
            }
        return result

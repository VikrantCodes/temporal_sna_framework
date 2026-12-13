"""Research-run artifact manager.

All new experiments live outside the frozen baseline directories and database.
"""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ArtifactManager:
    def __init__(self, root: str | Path = "research_runs", run_id: str | None = None):
        self.root = Path(root)
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = self.root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def stage_dir(self, stage: str) -> Path:
        p = self.run_dir / stage
        p.mkdir(parents=True, exist_ok=True)
        return p

    def write_json(self, name: str, value: Any, stage: str | None = None) -> Path:
        p = (self.stage_dir(stage) if stage else self.run_dir) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        def default(obj):
            if is_dataclass(obj):
                return asdict(obj)
            if hasattr(obj, "to_dict"):
                return obj.to_dict()
            if hasattr(obj, "item"):
                return obj.item()
            raise TypeError(type(obj).__name__)
        p.write_text(json.dumps(value, indent=2, default=default, sort_keys=True), encoding="utf-8")
        return p

    def write_jsonl(self, name: str, rows: list[dict], stage: str | None = None) -> Path:
        p = (self.stage_dir(stage) if stage else self.run_dir) / name
        p.write_text("".join(json.dumps(r, sort_keys=True, default=str) + "\n" for r in rows), encoding="utf-8")
        return p

    def write_dataframe(self, name: str, frame, stage: str | None = None) -> Path:
        p = (self.stage_dir(stage) if stage else self.run_dir) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        suffix = p.suffix.lower()
        if suffix == ".parquet":
            try:
                frame.to_parquet(p, index=False)
            except Exception as exc:
                fallback = p.with_suffix(".csv")
                frame.to_csv(fallback, index=False)
                self.write_json("artifact_fallback.json", {name: str(fallback), "reason": str(exc)}, stage)
                return fallback
        else:
            frame.to_csv(p, index=False)
        return p

    @staticmethod
    def hash_file(path: str | Path) -> str:
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def manifest(self, payload: dict[str, Any]) -> Path:
        payload = {
            "run_id": self.run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            **payload,
        }
        return self.write_json("manifest.json", payload)

"""
Exporter
========
Saves all experiment results to experiments/results/<experiment_id>/.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


RESULTS_ROOT = Path("experiments/results")


# ------------------------------------------------------------------
class Exporter:
    def __init__(self, experiment_id: str):
        self.experiment_id = experiment_id
        self.out_dir = RESULTS_ROOT / experiment_id
        self.out_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"[Exporter] Writing to {self.out_dir}")

    # ------------------------------------------------------------------
    def write_json(self, name: str, obj: Any) -> Path:
        path = self.out_dir / f"{name}.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=str)
        return path

    # ------------------------------------------------------------------
    def write_csv(self, name: str, rows: list[dict]) -> Path:
        path = self.out_dir / f"{name}.csv"
        if not rows:
            path.write_text("", encoding="utf-8")
            return path

        # Union of keys across rows (preserves column order of first row then adds new)
        keys: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    keys.append(k)
                    seen.add(k)

        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                flat = {
                    k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                    for k, v in row.items()
                }
                writer.writerow(flat)
        return path

    # ------------------------------------------------------------------
    def write_manifest(self, manifest: dict) -> Path:
        manifest = dict(manifest)
        manifest["experiment_id"] = self.experiment_id
        manifest["written_at"] = datetime.now(timezone.utc).isoformat()
        return self.write_json("manifest", manifest)
"""
Tier 3 Pilot CLI
================
    python -m experiments.run_tier3_pilot
"""

from __future__ import annotations

import logging
import sys
import uuid
from datetime import datetime, timezone

import yaml

from experiments.tier3.config import ACTIONS, PILOT_CONFIGS
from experiments.tier3.runner import Tier3PilotRunner
from experiments.tier3.exporter import Tier3PilotExporter


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_tier3_pilot")


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 90)
    logger.info("TIER 3 PILOT — 10 configs × 5 actions = 50 evaluations")
    logger.info("=" * 90)
    logger.info(f"Actions: {ACTIONS}")
    logger.info(f"λ = 0.5 | accept_threshold = 0.05")

    base_cfg = load_yaml("app/config/settings.yaml")
    base_cfg["dataset"]["mode"] = "sample"
    base_cfg["sna"]["metrics"]["compute_betweenness"] = False
    base_cfg["anomaly"]["detectors"]["isolation_forest"]["enabled"] = False
    base_cfg["agent"]["diagnostic_skip_llm"] = True

    experiment_id = (
        "tier3_pilot_"
        + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_" + uuid.uuid4().hex[:6]
    )
    logger.info(f"Experiment ID: {experiment_id}")

    runner = Tier3PilotRunner(base_cfg)
    rows, meta = runner.run_all()

    exporter = Tier3PilotExporter(experiment_id)
    info = exporter.write_all(rows, meta, base_cfg)

    print()
    print("=" * 90)
    print("TIER 3 PILOT COMPLETE")
    print("=" * 90)
    print(f"Experiment ID   : {experiment_id}")
    print(f"Output          : {info['root']}")
    print(f"Evaluations     : {len(rows)}")
    print(f"Runtime (s)     : {meta['runtime_seconds']:.2f}")
    print(f"Accepted        : {sum(1 for r in rows if r.accepted)}")
    print(f"Rejected        : {sum(1 for r in rows if not r.accepted)}")
    print(f"NO_ACTION rows  : {sum(1 for r in rows if r.action == 'NO_ACTION')}")
    print("=" * 90)
    return 0


if __name__ == "__main__":
    sys.exit(main())
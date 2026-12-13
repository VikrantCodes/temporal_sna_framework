"""
Full Tier 3 CLI
===============
    python -m experiments.run_tier3_full
"""

from __future__ import annotations

import logging
import sys
import uuid
from datetime import datetime, timezone

import yaml

from experiments.tier3.config_full import FULL_CONFIGS
from experiments.tier3.runner_full import Tier3FullRunner
from experiments.tier3.exporter_full import Tier3FullExporter


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_tier3_full")


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 90)
    logger.info("TIER 3 FULL — 150 configs × 5 actions = 750 evaluations")
    logger.info("=" * 90)

    base_cfg = load_yaml("app/config/settings.yaml")
    base_cfg["dataset"]["mode"] = "sample"
    base_cfg["sna"]["metrics"]["compute_betweenness"] = False
    base_cfg["anomaly"]["detectors"]["isolation_forest"]["enabled"] = False
    base_cfg["agent"]["diagnostic_skip_llm"] = True

    experiment_id = (
        "tier3_"
        + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_" + uuid.uuid4().hex[:6]
    )
    logger.info(f"Experiment ID: {experiment_id}")
    logger.info(f"Configs: {len(FULL_CONFIGS)}")
    logger.info("Starting full run — this may take 6–10 minutes")

    runner = Tier3FullRunner(base_cfg)
    rows, meta = runner.run_all()

    exporter = Tier3FullExporter(experiment_id)
    info = exporter.write_all(rows, meta, base_cfg)

    print()
    print("=" * 90)
    print("TIER 3 FULL COMPLETE")
    print("=" * 90)
    print(f"Experiment ID   : {experiment_id}")
    print(f"Output          : {info['root']}")
    print(f"Configs         : {meta['n_configurations']}")
    print(f"Evaluations     : {meta['n_evaluations']}")
    print(f"Runtime (s)     : {meta['runtime_seconds']:.2f}")
    n_acc = sum(1 for r in rows if r.accepted)
    print(f"Accepted        : {n_acc}")
    print(f"Rejected        : {len(rows) - n_acc}")
    print(f"NO_ACTION rows  : {sum(1 for r in rows if r.action == 'NO_ACTION')}")
    print("=" * 90)
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
Pilot CLI
=========
    python -m experiments.run_pilot
"""

from __future__ import annotations

import logging
import sys
import uuid
from datetime import datetime, timezone

import yaml

from experiments.pilot.config import (
    PILOT_RUNS,
    PILOT_THRESHOLDS,
    PILOT_DETECTORS,
)
from experiments.pilot.runner import PilotRunner
from experiments.pilot.exporter import PilotExporter


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_pilot")


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 100)
    logger.info("PILOT — 8-run validation of Tier 2 experiment harness")
    logger.info("=" * 100)
    logger.info(f"Runs         : {len(PILOT_RUNS)}")
    for spec in PILOT_RUNS:
        logger.info(f"  {spec.run_id:24s} track={spec.track} "
                    f"{spec.anomaly_type:22s} seed={spec.seed}")
    logger.info(f"Thresholds   : {PILOT_THRESHOLDS}")
    logger.info(f"Detectors    : {PILOT_DETECTORS}")
    logger.info("=" * 100)

    base_cfg = load_yaml("app/config/settings.yaml")
    # Force dev-mode overrides so pilot is self-contained
    base_cfg["dataset"]["mode"] = "sample"
    base_cfg["sna"]["metrics"]["compute_betweenness"] = False
    base_cfg["anomaly"]["detectors"]["isolation_forest"]["enabled"] = False
    base_cfg["agent"]["diagnostic_skip_llm"] = True

    experiment_id = (
        "pilot_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_" + uuid.uuid4().hex[:6]
    )
    logger.info(f"Experiment ID: {experiment_id}")

    runner = PilotRunner(base_cfg)
    results, meta = runner.run_all()

    exporter = PilotExporter(experiment_id)
    export_info = exporter.write_all(
        results=results,
        meta=meta,
        base_config=base_cfg,
        thresholds=PILOT_THRESHOLDS,
        detectors=PILOT_DETECTORS,
    )

    # ---- report ----
    print()
    print("=" * 100)
    print("PILOT COMPLETE")
    print("=" * 100)
    print(f"Experiment ID    : {export_info['experiment_id']}")
    print(f"Output root      : {export_info['root']}")
    print(f"Total runs       : {meta['n_runs']}")
    print(f"Total runtime    : {meta['total_runtime_seconds']} s")
    print()
    print("Row counts:")
    for k, v in export_info["counts"].items():
        print(f"  {k:22s} : {v}")
    print()
    print("Expected per_injection rows = 8 × 5 detectors × 3 thresholds = 120")
    print()
    print("VP preservation (Track B):")
    for r in results:
        if r.track != "B":
            continue
        ok = "✅" if r.volume_preservation_success else "❌"
        print(f"  {r.run_id:24s} vol_chg={r.volume_change_ratio*100:6.2f}% {ok}")
    print()
    print("Injection IDs (must be distinct per seed):")
    for r in results:
        print(f"  {r.run_id:24s} injection_id={r.injection_id}")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
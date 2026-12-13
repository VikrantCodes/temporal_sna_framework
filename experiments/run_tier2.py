"""
Tier 2 CLI
==========
    python -m experiments.run_tier2
"""

from __future__ import annotations

import logging
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone

import yaml

from experiments.tier2.config import (
    TIER2_RUNS,
    THRESHOLDS,
    DETECTORS,
)
from experiments.tier2.runner import Tier2Runner
from experiments.tier2.exporter import Tier2Exporter


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_tier2")


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 100)
    logger.info("TIER 2 — FULL 150-RUN EXPERIMENT")
    logger.info("=" * 100)

    # Matrix sanity
    by_track = Counter(r.track for r in TIER2_RUNS)
    by_type = Counter(r.anomaly_type for r in TIER2_RUNS)
    by_sev = Counter(r.severity for r in TIER2_RUNS)
    seeds = sorted({r.seed for r in TIER2_RUNS})

    logger.info(f"Total runs      : {len(TIER2_RUNS)}")
    logger.info(f"Track A / B     : {by_track['A']} / {by_track['B']}")
    logger.info(f"Seeds           : {seeds}")
    logger.info(f"Severities      : {list(by_sev)}")
    logger.info("Anomaly types:")
    for t, n in sorted(by_type.items()):
        logger.info(f"  {t:28s} : {n}")
    logger.info(f"Detectors       : {DETECTORS}")
    logger.info(f"Thresholds      : {THRESHOLDS}")
    logger.info("IF / Mitigation / AI / GNN : DISABLED")
    logger.info("=" * 100)

    assert len(TIER2_RUNS) == 150, f"Expected 150 runs, got {len(TIER2_RUNS)}"
    assert by_track["A"] == 90
    assert by_track["B"] == 60

    base_cfg = load_yaml("app/config/settings.yaml")
    base_cfg["dataset"]["mode"] = "sample"
    base_cfg["sna"]["metrics"]["compute_betweenness"] = False
    base_cfg["anomaly"]["detectors"]["isolation_forest"]["enabled"] = False
    base_cfg["agent"]["diagnostic_skip_llm"] = True

    experiment_id = (
        "tier2_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_" + uuid.uuid4().hex[:6]
    )
    logger.info(f"Experiment ID   : {experiment_id}")

    runner = Tier2Runner(base_cfg)
    results, meta = runner.run_all()

    exporter = Tier2Exporter(experiment_id)
    export_info = exporter.write_all(
        results=results,
        meta=meta,
        base_config=base_cfg,
        thresholds=THRESHOLDS,
        detectors=DETECTORS,
    )

    # ---------- Report ----------
    print()
    print("=" * 100)
    print("TIER 2 COMPLETE")
    print("=" * 100)
    print(f"Experiment ID    : {export_info['experiment_id']}")
    print(f"Output root      : {export_info['root']}")
    print(f"Total runs       : {meta['n_runs']}  (failures: {meta['n_failures']})")
    print(f"Total runtime    : {meta['total_runtime_seconds']} s")
    print()
    print("Row counts:")
    for k, v in export_info["counts"].items():
        print(f"  {k:22s} : {v}")
    print()
    print("Expected per_injection = 150 × 5 × 3 = 2250")

    # VP summary
    track_b = [r for r in results if r.track == "B"]
    vp_ok = sum(1 for r in track_b if r.volume_preservation_success)
    print()
    print(f"Track B VP success: {vp_ok}/{len(track_b)}")

    if meta["failures"]:
        print()
        print("FAILURES:")
        for rid, err in meta["failures"]:
            print(f"  {rid}: {err}")

    print("=" * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
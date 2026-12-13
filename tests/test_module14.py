"""
Module 14 Verification
======================
    python -m tests.test_module14
"""

import logging
import sys

import yaml

from experiments.runner import ExperimentRunner, ExperimentConfig
from experiments.injector import InjectionSpec


logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("test_module14")


def main() -> int:
    with open("app/config/settings.yaml", "r") as f:
        base = yaml.safe_load(f)

    base["dataset"]["mode"] = "sample"
    base["dataset"]["sample"]["max_events"] = 5000
    base["stream"]["window_minutes"] = 15
    base["anomaly"]["min_history_windows"] = 22
    base["sna"]["metrics"]["compute_betweenness"] = False
    base["anomaly"]["detectors"]["isolation_forest"]["enabled"] = False
    base["agent"]["diagnostic_skip_llm"] = True

    specs = [
        InjectionSpec("NODE_ACTIVITY_BURST", 40, "medium", 1, 3, 101),
        InjectionSpec("EDGE_BURST", 55, "medium", 1, 0, 201),
    ]

    cfg = ExperimentConfig(
        experiment_id="test_module14",
        seed=1,
        dataset_name="higgs",
        dataset_mode="sample",
        event_count=5000,
        window_minutes=15,
        warmup_windows=22,
        anomaly_types=["NODE_ACTIVITY_BURST", "EDGE_BURST"],
        injections=specs,
        tolerance=2,
        detector_names=["volume", "sna", "zscore", "ewma", "fusion"],
    )

    runner = ExperimentRunner(base, cfg)
    result = runner.run()

    assert result["n_windows"] > 0
    assert result["n_injections"] == 2
    assert len(result["metrics_by_detector"]) == 5
    for name, m in result["metrics_by_detector"].items():
        assert 0.0 <= m["precision"] <= 1.0
        assert 0.0 <= m["recall"] <= 1.0
        assert 0.0 <= m["f1"] <= 1.0

    logger.warning("✅ MODULE 14 VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
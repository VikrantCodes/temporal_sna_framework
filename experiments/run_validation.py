"""
First Validation Run — Module 14
================================
Runs the tiny development experiment to verify the harness works end-to-end.

Run:
    python -m experiments.run_validation
"""

from __future__ import annotations

import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

from experiments.runner import ExperimentRunner, ExperimentConfig
from experiments.injector import InjectionSpec


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("validation")


# ------------------------------------------------------------------
def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------
def main() -> int:
    logger.info("=" * 90)
    logger.info("MODULE 14 — FIRST VALIDATION RUN")
    logger.info("=" * 90)

    exp_cfg = load_yaml("experiments/config_experiment.yaml")
    base_cfg_path = exp_cfg["experiment"]["base_config"]
    base_cfg = load_yaml(base_cfg_path)

    # Force dev mode for validation (in case user forgot)
    base_cfg["dataset"]["mode"] = "sample"
    base_cfg["dataset"]["sample"]["max_events"] = 5000
    base_cfg["stream"]["window_minutes"] = 15
    base_cfg["anomaly"]["min_history_windows"] = 22
    base_cfg["sna"]["metrics"]["compute_betweenness"] = False
    base_cfg["anomaly"]["detectors"]["isolation_forest"]["enabled"] = False
    base_cfg["agent"]["diagnostic_skip_llm"] = True

    warmup = int(base_cfg["anomaly"]["min_history_windows"])
    window_minutes = int(base_cfg["stream"]["window_minutes"])
    events = int(base_cfg["dataset"]["sample"]["max_events"])
    seed = int(exp_cfg["experiment"]["seed"])
    tolerance = int(exp_cfg["experiment"]["tolerance"])

    # Build injection specs
    specs: list[InjectionSpec] = []
    for spec_dict in exp_cfg["experiment"]["injections"]:
        specs.append(InjectionSpec(
            anomaly_type=spec_dict["anomaly_type"],
            target_window=int(spec_dict["target_window"]),
            severity=spec_dict.get("severity", "medium"),
            duration_windows=int(spec_dict.get("duration_windows", 1)),
            n_nodes=int(spec_dict.get("n_nodes", 3)),
            seed=int(spec_dict.get("seed", seed)),
        ))

    experiment_id = (
        "exp_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_" + uuid.uuid4().hex[:6]
    )

    cfg = ExperimentConfig(
        experiment_id=experiment_id,
        seed=seed,
        dataset_name=base_cfg["dataset"]["name"],
        dataset_mode=base_cfg["dataset"]["mode"],
        event_count=events,
        window_minutes=window_minutes,
        warmup_windows=warmup,
        anomaly_types=sorted({s.anomaly_type for s in specs}),
        injections=specs,
        tolerance=tolerance,
        detector_names=["volume", "sna", "zscore", "ewma", "fusion"],
    )

    logger.info(f"Experiment ID   : {experiment_id}")
    logger.info(f"Dataset         : {cfg.dataset_name} ({cfg.dataset_mode}, {cfg.event_count} events)")
    logger.info(f"Window          : {cfg.window_minutes} min")
    logger.info(f"Warm-up         : {cfg.warmup_windows} windows")
    logger.info(f"Tolerance       : ±{cfg.tolerance} windows")
    logger.info(f"Injections      : {len(specs)}")
    for s in specs:
        logger.info(f"  - {s.anomaly_type:24s} @ w={s.target_window} [{s.severity}]")
    logger.info("=" * 90)

    runner = ExperimentRunner(base_cfg, cfg)
    result = runner.run()

    # ---------- Report ----------
    print()
    print("=" * 90)
    print("EXPERIMENT RESULT SUMMARY")
    print("=" * 90)
    print(f"Experiment ID      : {result['experiment_id']}")
    print(f"Windows processed  : {result['n_windows']}")
    print(f"Events processed   : {cfg.event_count}")
    print(f"Injections         : {result['n_injections']}")
    print(f"Elapsed (s)        : {result['elapsed_seconds']}")
    print(f"Results directory  : {result['results_dir']}")
    print("=" * 90)

    print()
    print("GROUND TRUTH BY TYPE")
    print("-" * 90)
    by_type: dict[str, int] = {}
    for inj in result["injection_records"]:
        by_type[inj["anomaly_type"]] = by_type.get(inj["anomaly_type"], 0) + 1
    for atype, n in by_type.items():
        print(f"  {atype:30s} : {n}")
    print("-" * 90)

    print()
    print("DETECTOR COMPARISON")
    print("-" * 110)
    hdr = f"{'detector':10s} | {'precision':>9s} | {'recall':>7s} | {'f1':>6s} | {'pr_auc':>7s} | {'FA_count':>8s} | {'FA_rate':>7s} | {'mean_delay':>10s}"
    print(hdr)
    print("-" * 110)
    for det_name, m in result["metrics_by_detector"].items():
        print(
            f"{det_name:10s} | "
            f"{m['precision']:>9.4f} | "
            f"{m['recall']:>7.4f} | "
            f"{m['f1']:>6.4f} | "
            f"{m['pr_auc']:>7.4f} | "
            f"{m['false_alarm_count']:>8d} | "
            f"{m['false_alarm_rate']:>7.4f} | "
            f"{m['mean_detection_delay']:>10.3f}"
        )
    print("-" * 110)

    print()
    print("DETECTOR × ANOMALY TYPE (recall)")
    print("-" * 90)
    for det_name, m in result["metrics_by_detector"].items():
        per = m["per_injection"]
        by_t: dict[str, dict] = {}
        for pi in per:
            t = pi["anomaly_type"]
            if t not in by_t:
                by_t[t] = {"n": 0, "tp": 0}
            by_t[t]["n"] += 1
            if pi["detected"]:
                by_t[t]["tp"] += 1
        parts = [
            f"{t}: {s['tp']}/{s['n']}"
            for t, s in sorted(by_t.items())
        ]
        print(f"  {det_name:10s} -> {' | '.join(parts)}")
    print("-" * 90)

    print()
    print("FILES WRITTEN")
    print("-" * 90)
    out = Path(result["results_dir"])
    for p in sorted(out.glob("*")):
        size = p.stat().st_size
        print(f"  {p.name:35s} {size:>8d} bytes")
    print("-" * 90)

    print()
    print("=" * 90)
    print("✅ VALIDATION RUN COMPLETE — harness works end-to-end")
    print("=" * 90)
    return 0


if __name__ == "__main__":
    sys.exit(main())
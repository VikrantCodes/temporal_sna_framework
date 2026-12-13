"""
6-Anomaly Validation Run
========================
Run:
    python -m experiments.run_validation_6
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
logger = logging.getLogger("validation6")


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 90)
    logger.info("MODULE 14 — SIX-ANOMALY VALIDATION")
    logger.info("=" * 90)

    exp_cfg = load_yaml("experiments/config_experiment.yaml")
    base_cfg = load_yaml(exp_cfg["experiment"]["base_config"])

    base_cfg["dataset"]["mode"] = "sample"
    base_cfg["dataset"]["sample"]["max_events"] = 5000
    base_cfg["stream"]["window_minutes"] = 15
    base_cfg["anomaly"]["min_history_windows"] = 22
    base_cfg["sna"]["metrics"]["compute_betweenness"] = False
    base_cfg["anomaly"]["detectors"]["isolation_forest"]["enabled"] = False
    base_cfg["agent"]["diagnostic_skip_llm"] = True

    specs: list[InjectionSpec] = []
    for sd in exp_cfg["experiment"]["injections"]:
        specs.append(InjectionSpec(
            anomaly_type=sd["anomaly_type"],
            target_window=int(sd["target_window"]),
            severity=sd.get("severity", "medium"),
            duration_windows=int(sd.get("duration_windows", 1)),
            persist_windows=int(sd.get("persist_windows", 0)),
            n_nodes=int(sd.get("n_nodes", 0)),
            mode=sd.get("mode"),
            preserve_volume=bool(sd.get("preserve_volume", False)),
            seed=int(sd.get("seed", 42)),
        ))

    experiment_id = (
        "exp6_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_" + uuid.uuid4().hex[:6]
    )

    cfg = ExperimentConfig(
        experiment_id=experiment_id,
        seed=int(exp_cfg["experiment"]["seed"]),
        dataset_name=base_cfg["dataset"]["name"],
        dataset_mode=base_cfg["dataset"]["mode"],
        event_count=int(base_cfg["dataset"]["sample"]["max_events"]),
        window_minutes=int(base_cfg["stream"]["window_minutes"]),
        warmup_windows=int(base_cfg["anomaly"]["min_history_windows"]),
        anomaly_types=sorted({s.anomaly_type for s in specs}),
        injections=specs,
        tolerance=int(exp_cfg["experiment"]["tolerance"]),
        detector_names=["volume", "sna", "zscore", "ewma", "fusion"],
    )

    logger.info(f"Experiment ID : {experiment_id}")
    logger.info(f"Events        : {cfg.event_count}")
    logger.info(f"Injections    : {len(specs)}")
    for s in specs:
        logger.info(f"  - {s.anomaly_type:26s} @ w={s.target_window:3d} "
                    f"[{s.severity}] mode={s.mode} preserve_vol={s.preserve_volume}")
    logger.info("=" * 90)

    runner = ExperimentRunner(base_cfg, cfg)
    result = runner.run()

    # ---------- Report ----------
    print()
    print("=" * 100)
    print("SIX-ANOMALY VALIDATION — SUMMARY")
    print("=" * 100)
    print(f"Experiment ID      : {result['experiment_id']}")
    print(f"Windows processed  : {result['n_windows']}")
    print(f"Events processed   : {cfg.event_count}")
    print(f"Injections         : {result['n_injections']}")
    print(f"Elapsed (s)        : {result['elapsed_seconds']}")
    print(f"Results directory  : {result['results_dir']}")
    print("=" * 100)

    print()
    print("INJECTION GROUND TRUTH")
    print("-" * 100)
    print(f"{'id':10s} | {'type':28s} | {'severity':8s} | "
          f"{'win':>5s} | {'span':>5s} | {'nodes':>5s} | "
          f"{'events':>6s} | {'removed':>7s} | {'mode':12s}")
    print("-" * 100)
    for inj in result["injection_records"]:
        span = inj["end_window"] - inj["start_window"] + 1
        print(f"{inj['injection_id']:10s} | "
              f"{inj['anomaly_type']:28s} | "
              f"{inj['severity']:8s} | "
              f"{inj['start_window']:>5d} | "
              f"{span:>5d} | "
              f"{len(inj['affected_nodes']):>5d} | "
              f"{inj['n_events_injected']:>6d} | "
              f"{inj['n_baseline_events_removed']:>7d} | "
              f"{(inj.get('mode') or '-'):12s}")
    print("-" * 100)

    print()
    print("DETECTOR COMPARISON")
    print("-" * 120)
    print(f"{'detector':10s} | {'P':>6s} | {'R':>6s} | {'F1':>6s} | "
          f"{'AUC':>6s} | {'FA':>4s} | {'FA%':>6s} | {'delay':>6s}")
    print("-" * 120)
    for det, m in result["metrics_by_detector"].items():
        print(f"{det:10s} | "
              f"{m['precision']:>6.4f} | "
              f"{m['recall']:>6.4f} | "
              f"{m['f1']:>6.4f} | "
              f"{m['pr_auc']:>6.4f} | "
              f"{m['false_alarm_count']:>4d} | "
              f"{m['false_alarm_rate']:>6.4f} | "
              f"{m['mean_detection_delay']:>6.3f}")
    print("-" * 120)

    print()
    print("PER-INJECTION DETECTION (by anomaly type)")
    print("-" * 100)
    for inj in result["injection_records"]:
        iid = inj["injection_id"]
        atype = inj["anomaly_type"]
        print(f"  {iid} ({atype}):")
        for det, m in result["metrics_by_detector"].items():
            matched = next(
                (pi for pi in m["per_injection"] if pi["injection_id"] == iid),
                None,
            )
            if matched:
                status = "DETECTED" if matched["detected"] else "missed"
                delay = matched["detection_delay"]
                delay_str = f"delay={delay}" if delay is not None else "delay=-"
                print(f"    {det:10s} : {status:8s} {delay_str}")
    print("-" * 100)

    print()
    print("FILES WRITTEN")
    print("-" * 100)
    for p in sorted(Path(result["results_dir"]).glob("*")):
        print(f"  {p.name:40s} {p.stat().st_size:>8d} bytes")
    print("-" * 100)

    print()
    print("=" * 100)
    print("✅ SIX-ANOMALY VALIDATION COMPLETE")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
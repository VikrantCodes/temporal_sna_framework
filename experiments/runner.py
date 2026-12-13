"""
Experiment Runner
=================
Orchestrates an experiment run:
    1. Loads base config + experiment config
    2. Loads events from dataset adapter
    3. Injects synthetic anomalies
    4. Replays through SNA + feature extraction
    5. Feeds feature vectors to each baseline detector
    6. Computes detection metrics per detector
    7. Saves all results

No core framework files are modified. Only existing components are reused.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine
from app.features import TemporalFeatureExtractor

from experiments.baselines import build_default_baselines, BaselineResult
from experiments.realistic_injector import RealisticTemporalInjector as Injector
from experiments.injector import InjectionSpec, InjectionRecord
from experiments.metrics import compute_detection_metrics
from experiments.exporter import Exporter

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    experiment_id: str
    seed: int
    dataset_name: str
    dataset_mode: str
    event_count: int
    window_minutes: int
    warmup_windows: int
    anomaly_types: list[str]
    injections: list[InjectionSpec]
    tolerance: int
    detector_names: list[str]

    def to_manifest(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "dataset_name": self.dataset_name,
            "dataset_mode": self.dataset_mode,
            "event_count": self.event_count,
            "window_minutes": self.window_minutes,
            "warmup_windows": self.warmup_windows,
            "anomaly_types": list(self.anomaly_types),
            "injections": [
                {
                    "anomaly_type": s.anomaly_type,
                    "target_window": s.target_window,
                    "severity": s.severity,
                    "duration_windows": s.duration_windows,
                    "n_nodes": s.n_nodes,
                    "seed": s.seed,
                }
                for s in self.injections
            ],
            "tolerance": self.tolerance,
            "detector_names": list(self.detector_names),
        }


# ------------------------------------------------------------------
class ExperimentRunner:
    def __init__(self, base_config: dict, exp_config: ExperimentConfig):
        self.base_config = base_config
        self.cfg = exp_config

        self.adapter = get_adapter(
            base_config["dataset"]["adapter"], base_config["dataset"]
        )
        self.cleaner = EventCleaner(
            base_config.get("preprocessing", {}).get("cleaner", {})
        )
        self.normalizer = EventNormalizer(
            base_config.get("preprocessing", {}).get("normalizer", {})
        )
        self.replay = ReplayEngine(base_config.get("stream", {}))
        self.builder = DynamicGraphBuilder(base_config.get("graph", {}))
        self.sna_engine = SNAEngine(base_config.get("sna", {}))
        self.extractor = TemporalFeatureExtractor(
            base_config.get("features", {})
        )

        self.exporter = Exporter(exp_config.experiment_id)

    # ------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        t0 = time.perf_counter()

        # 1. Load base events
        logger.info(f"[Runner] Loading dataset: {self.cfg.dataset_name} "
                    f"(mode={self.cfg.dataset_mode})")
        self.adapter.load()
        base_events = list(self.adapter.iter_events())
        logger.info(f"[Runner] Loaded {len(base_events)} base events")

        # 2. Inject anomalies
        injector = Injector(
            window_minutes=self.cfg.window_minutes,
            warmup_windows=self.cfg.warmup_windows,
            seed=self.cfg.seed,
        )
        injected_events, injection_records = injector.inject(
            base_events, self.cfg.injections
        )
        logger.info(f"[Runner] Injected {len(injection_records)} anomalies")

        # 3. Replay through SNA + feature extraction
        logger.info("[Runner] Running pipeline on injected stream ...")
        cleaned = self.cleaner.clean(iter(injected_events))
        normalized = self.normalizer.normalize(cleaned)
        windows = self.replay.replay(normalized)

        fv_by_window: dict[int, Any] = {}
        sna_by_window: dict[int, Any] = {}
        for snap in self.builder.build_from_windows(windows):
            sna = self.sna_engine.compute(snap)
            fv = self.extractor.extract(sna)
            fv_by_window[snap.window_id] = fv
            sna_by_window[snap.window_id] = sna

        n_windows = len(fv_by_window)
        logger.info(f"[Runner] Computed {n_windows} windows")

        # 4. Run each baseline detector
        baselines = build_default_baselines(self.base_config)
        det_results: dict[str, list[BaselineResult]] = {}

        for det in baselines:
            results: list[BaselineResult] = []
            for wid in sorted(fv_by_window.keys()):
                results.append(det.update(fv_by_window[wid]))
            det_results[det.name] = results
            n_alerts = sum(1 for r in results if r.is_anomaly)
            logger.info(
                f"[Runner] Detector {det.name:10s}: "
                f"{n_alerts} alerts across {len(results)} windows"
            )

        # 5. Compute detection metrics
        logger.info("[Runner] Computing detection metrics ...")
        metrics_by_detector: dict[str, dict] = {}
        for det_name, results in det_results.items():
            m = compute_detection_metrics(
                detector_name=det_name,
                results=results,
                injections=injection_records,
                tolerance=self.cfg.tolerance,
                total_windows=n_windows,
            )
            metrics_by_detector[det_name] = m.to_dict()

        # 6. Save
        logger.info("[Runner] Saving results ...")
        self._save(
            det_results=det_results,
            metrics_by_detector=metrics_by_detector,
            injection_records=injection_records,
            n_windows=n_windows,
            elapsed=time.perf_counter() - t0,
        )

        return {
            "experiment_id": self.cfg.experiment_id,
            "n_windows": n_windows,
            "n_injections": len(injection_records),
            "detectors": list(det_results.keys()),
            "metrics_by_detector": metrics_by_detector,
            "injection_records": [r.to_dict() for r in injection_records],
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "results_dir": str(self.exporter.out_dir),
        }

    # ------------------------------------------------------------------
    def _save(
        self,
        det_results: dict[str, list[BaselineResult]],
        metrics_by_detector: dict[str, dict],
        injection_records: list[InjectionRecord],
        n_windows: int,
        elapsed: float,
    ) -> None:
        # Per-window results
        per_window_rows: list[dict] = []
        for det_name, results in det_results.items():
            for r in results:
                per_window_rows.append({
                    "detector": det_name,
                    "window_id": r.window_id,
                    "score": round(r.score, 6),
                    "is_anomaly": int(r.is_anomaly),
                })
        self.exporter.write_csv("per_window_results", per_window_rows)

        # Per-injection results
        inj_rows: list[dict] = []
        for m in metrics_by_detector.values():
            for pi in m["per_injection"]:
                inj_rows.append({"detector": m["detector_name"], **pi})
        self.exporter.write_csv("per_injection_results", inj_rows)

        # Detector comparison
        detector_rows = [
            {
                "detector": m["detector_name"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "pr_auc": m["pr_auc"],
                "false_alarm_rate": m["false_alarm_rate"],
                "false_alarm_count": m["false_alarm_count"],
                "mean_detection_delay": m["mean_detection_delay"],
                "median_detection_delay": m["median_detection_delay"],
                "n_windows": m["n_windows"],
                "n_injections": m["n_injections"],
            }
            for m in metrics_by_detector.values()
        ]
        self.exporter.write_csv("detector_comparison", detector_rows)

        # Detector × anomaly type
        by_type_rows: list[dict] = []
        for m in metrics_by_detector.values():
            det = m["detector_name"]
            by_type: dict[str, dict] = {}
            for pi in m["per_injection"]:
                atype = pi["anomaly_type"]
                if atype not in by_type:
                    by_type[atype] = {"n": 0, "tp": 0, "delay_sum": 0.0, "delay_n": 0}
                by_type[atype]["n"] += 1
                if pi["detected"]:
                    by_type[atype]["tp"] += 1
                    if pi["detection_delay"] is not None:
                        by_type[atype]["delay_sum"] += pi["detection_delay"]
                        by_type[atype]["delay_n"] += 1

            for atype, s in by_type.items():
                by_type_rows.append({
                    "detector": det,
                    "anomaly_type": atype,
                    "n_injections": s["n"],
                    "detected": s["tp"],
                    "recall_by_type": round(s["tp"] / s["n"], 4) if s["n"] else 0.0,
                    "mean_delay_by_type": round(
                        s["delay_sum"] / s["delay_n"], 3
                    ) if s["delay_n"] else 0.0,
                })
        self.exporter.write_csv("detector_by_anomaly_type", by_type_rows)

        # Aggregate summary (JSON)
        summary = {
            "n_windows": n_windows,
            "n_injections": len(injection_records),
            "detector_count": len(det_results),
            "detectors": {
                name: {
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "false_alarms": m["false_alarm_count"],
                }
                for name, m in metrics_by_detector.items()
            },
            "elapsed_seconds": round(elapsed, 2),
        }
        self.exporter.write_json("aggregate_summary", summary)

        # Manifest
        manifest = {
            **self.cfg.to_manifest(),
            "n_windows": n_windows,
            "n_injections": len(injection_records),
            "detector_metrics": metrics_by_detector,
            "elapsed_seconds": round(elapsed, 2),
        }
        self.exporter.write_manifest(manifest)

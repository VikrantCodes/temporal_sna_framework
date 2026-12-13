"""
Pilot Runner
============
Orchestrates the 8 pilot runs. Reuses existing framework modules.

Frozen design §5, §6, §12.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine
from app.features import TemporalFeatureExtractor

from experiments.realistic_injector import RealisticTemporalInjector as Injector
from experiments.injector import InjectionSpec, InjectionRecord
from experiments.window_selector import select_dense_windows
from experiments.baselines import build_default_baselines, BaselineResult

from experiments.pilot.config import (
    PILOT_RUNS,
    PILOT_THRESHOLDS,
    PILOT_DETECTORS,
    PilotRunSpec,
    TRACK_A_EVENTS,
    TRACK_B_EVENTS,
    WINDOW_MINUTES,
    WARMUP_WINDOWS,
    TOLERANCE,
    VP_TOLERANCE,
)

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    run_id: str
    seed: int
    track: str
    anomaly_type: str
    severity: str
    injection_id: str
    anomaly_start_window: int
    anomaly_end_window: int
    target_window: int
    volume_change_ratio: float
    volume_preservation_success: bool
    n_events_injected: int
    n_baseline_events_removed: int
    runtime_seconds: float
    event_count: int

    detector_scores: dict[str, dict[int, float]] = field(default_factory=dict)
    structural_deltas: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "track": self.track,
            "anomaly_type": self.anomaly_type,
            "severity": self.severity,
            "injection_id": self.injection_id,
            "anomaly_start_window": self.anomaly_start_window,
            "anomaly_end_window": self.anomaly_end_window,
            "target_window": self.target_window,
            "volume_change_ratio": round(self.volume_change_ratio, 6),
            "volume_preservation_success": self.volume_preservation_success,
            "n_events_injected": self.n_events_injected,
            "n_baseline_events_removed": self.n_baseline_events_removed,
            "runtime_seconds": round(self.runtime_seconds, 3),
            "event_count": self.event_count,
        }


# ------------------------------------------------------------------
class PilotRunner:
    def __init__(self, base_config: dict):
        self.base_config = base_config
        self._events_5k: list | None = None
        self._events_50k: list | None = None
        self._track_b_targets: dict[str, int] | None = None

    # ------------------------------------------------------------------
    def _load_events(self, sample_events: int):
        cfg = dict(self.base_config)
        cfg["dataset"] = dict(self.base_config["dataset"])
        cfg["dataset"]["mode"] = "sample"
        cfg["dataset"]["sample"] = dict(self.base_config["dataset"].get("sample", {}))
        cfg["dataset"]["sample"]["max_events"] = sample_events

        adapter = get_adapter(cfg["dataset"]["adapter"], cfg["dataset"])
        adapter.load()
        return list(adapter.iter_events())

    # ------------------------------------------------------------------
    def _get_events(self, track: str) -> list:
        if track == "A":
            if self._events_5k is None:
                logger.info("[Pilot] Loading 5000 events (Track A)")
                self._events_5k = self._load_events(TRACK_A_EVENTS)
            return self._events_5k
        else:
            if self._events_50k is None:
                logger.info("[Pilot] Loading 50000 events (Track B)")
                self._events_50k = self._load_events(TRACK_B_EVENTS)
            return self._events_50k

    # ------------------------------------------------------------------
    def _get_track_b_targets(self) -> dict[str, int]:
        """Auto-select 2 dense windows for the two Track B anomaly types."""
        if self._track_b_targets is not None:
            return self._track_b_targets

        events = self._get_events("B")
        selected = select_dense_windows(
            events=events,
            window_minutes=WINDOW_MINUTES,
            warmup_windows=WARMUP_WINDOWS,
            n_windows=2,
            min_baseline_events=200,
            min_spacing=5,
        )
        if len(selected) < 2:
            raise RuntimeError(
                f"Track B requires 2 dense windows; found {len(selected)}"
            )
        self._track_b_targets = {
            "EDGE_BURST": selected[0],
            "COORDINATED_GROUP": selected[1],
        }
        logger.info(f"[Pilot] Track B targets: {self._track_b_targets}")
        return self._track_b_targets

    # ------------------------------------------------------------------
    def _build_spec(self, spec: PilotRunSpec) -> InjectionSpec:
        if spec.track == "A":
            target_w = spec.target_window
            preserve = False
        else:
            targets = self._get_track_b_targets()
            target_w = targets[spec.anomaly_type]
            preserve = True

        kwargs = dict(
            anomaly_type=spec.anomaly_type,
            target_window=int(target_w),
            severity=spec.severity,
            duration_windows=1,
            preserve_volume=preserve,
            seed=spec.seed,
        )
        # Community perturbation not used in pilot
        return InjectionSpec(**kwargs)

    # ------------------------------------------------------------------
    def _run_pipeline(self, events: list):
        """Runs cleaner + normalizer + replay + graph + SNA + features."""
        cleaner = EventCleaner({"allow_self_loops": False, "deduplicate": True})
        normalizer = EventNormalizer({"lowercase_nodes": True, "strip_whitespace": True})
        replay = ReplayEngine({
            "window_minutes": WINDOW_MINUTES,
            "replay_speed": "fast",
            "start_time": None, "end_time": None, "max_windows": None,
        })
        builder = DynamicGraphBuilder({
            "directed": True, "weighted": True, "history_size": 24,
            "keep_cumulative_history": False, "track_interaction_types": True,
        })
        sna_engine = SNAEngine({
            "metrics": {
                "compute_path_length": False, "max_path_length_nodes": 500,
                "compute_betweenness": False, "betweenness_k": 50,
                "compute_closeness": False, "compute_pagerank": True,
            },
            "communities": {"algorithm": "louvain", "resolution": 1.0, "seed": 42},
        })
        extractor = TemporalFeatureExtractor({
            "rolling_window": 20, "top_k_nodes": 10, "track_node_deltas": True,
        })

        cleaned = cleaner.clean(iter(events))
        normalized = normalizer.normalize(cleaned)
        windows = replay.replay(normalized)

        sna_by_w = {}
        fv_by_w = {}
        for snap in builder.build_from_windows(windows):
            sna = sna_engine.compute(snap)
            fv = extractor.extract(sna)
            sna_by_w[snap.window_id] = sna
            fv_by_w[snap.window_id] = fv
        return sna_by_w, fv_by_w

    # ------------------------------------------------------------------
    def _run_detectors(self, fv_by_w: dict) -> dict[str, dict[int, float]]:
        baselines = build_default_baselines(self.base_config)
        window_ids = sorted(fv_by_w.keys())
        out: dict[str, dict[int, float]] = {}
        for det in baselines:
            scores: dict[int, float] = {}
            for wid in window_ids:
                r: BaselineResult = det.update(fv_by_w[wid])
                scores[wid] = float(r.score)
            out[det.name] = scores
        return out

    # ------------------------------------------------------------------
    def _structural_deltas(self, sna_by_w: dict, target_window: int) -> dict[str, float]:
        a = sna_by_w.get(target_window - 1)
        b = sna_by_w.get(target_window)
        if a is None or b is None:
            return {
                "delta_density": 0.0,
                "delta_avg_degree": 0.0,
                "delta_clustering": 0.0,
                "delta_modularity": 0.0,
                "delta_community_count": 0.0,
                "delta_giant_component_ratio": 0.0,
            }
        return {
            "delta_density": float(b.network.density - a.network.density),
            "delta_avg_degree": float(b.network.avg_degree - a.network.avg_degree),
            "delta_clustering": float(b.network.avg_clustering - a.network.avg_clustering),
            "delta_modularity": float(b.communities.modularity - a.communities.modularity),
            "delta_community_count": int(b.communities.num_communities - a.communities.num_communities),
            "delta_giant_component_ratio": float(
                b.network.giant_component_ratio - a.network.giant_component_ratio
            ),
        }

    # ------------------------------------------------------------------
    def run_one(self, spec: PilotRunSpec) -> RunResult:
        logger.info(f"[Pilot] Run {spec.run_id}: {spec.anomaly_type} "
                    f"track={spec.track} seed={spec.seed}")
        t0 = time.perf_counter()

        events = self._get_events(spec.track)
        inj_spec = self._build_spec(spec)

        injector = Injector(
            window_minutes=WINDOW_MINUTES,
            warmup_windows=WARMUP_WINDOWS,
            seed=spec.seed,
            volume_preservation_tolerance=VP_TOLERANCE,
        )
        injected, records = injector.inject(list(events), [inj_spec])
        assert len(records) == 1, f"Expected 1 record, got {len(records)}"
        rec: InjectionRecord = records[0]

        sna_by_w, fv_by_w = self._run_pipeline(injected)
        detector_scores = self._run_detectors(fv_by_w)

        structural = self._structural_deltas(sna_by_w, rec.start_window)

        runtime = time.perf_counter() - t0

        return RunResult(
            run_id=spec.run_id,
            seed=spec.seed,
            track=spec.track,
            anomaly_type=spec.anomaly_type,
            severity=spec.severity,
            injection_id=rec.injection_id,
            anomaly_start_window=rec.start_window,
            anomaly_end_window=rec.end_window,
            target_window=rec.start_window,
            volume_change_ratio=rec.volume_change_ratio,
            volume_preservation_success=rec.volume_preservation_success,
            n_events_injected=rec.n_events_injected,
            n_baseline_events_removed=rec.n_baseline_events_removed,
            runtime_seconds=runtime,
            event_count=len(events),
            detector_scores=detector_scores,
            structural_deltas=structural,
        )

    # ------------------------------------------------------------------
    def run_all(self) -> tuple[list[RunResult], dict]:
        logger.info("=" * 90)
        logger.info("PILOT — running 8 configurations")
        logger.info("=" * 90)

        results: list[RunResult] = []
        t0 = time.perf_counter()
        for spec in PILOT_RUNS:
            results.append(self.run_one(spec))
        total_runtime = time.perf_counter() - t0

        meta = {
            "n_runs": len(results),
            "total_runtime_seconds": round(total_runtime, 3),
            "track_b_targets": self._track_b_targets or {},
        }
        logger.info(f"[Pilot] Completed {len(results)} runs in {total_runtime:.2f}s")
        return results, meta

"""
Tier 2 Runner
=============
Runs the 150 configurations. Reuses validated pilot code paths.

Frozen design §5, §6, §11.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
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

from experiments.tier2.config import (
    TIER2_RUNS,
    Tier2RunSpec,
    TRACK_A_EVENTS,
    TRACK_B_EVENTS,
    WINDOW_MINUTES,
    WARMUP_WINDOWS,
    VP_TOLERANCE,
    TRACK_B_TYPES,
    SEVERITIES,
)

logger = logging.getLogger(__name__)


@dataclass
class Tier2RunResult:
    run_id: str
    seed: int
    track: str
    anomaly_type: str
    severity: str
    mode: str | None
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
    sna_by_window: dict[int, Any] = field(default_factory=dict)
    structural_deltas: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "track": self.track,
            "anomaly_type": self.anomaly_type,
            "severity": self.severity,
            "mode": self.mode,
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
class Tier2Runner:
    def __init__(self, base_config: dict):
        self.base_config = base_config
        self._events_5k: list | None = None
        self._events_50k: list | None = None
        self._track_b_windows: dict[tuple[str, str], int] | None = None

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

    def _get_events(self, track: str) -> list:
        if track == "A":
            if self._events_5k is None:
                logger.info("[Tier2] Loading 5000 events (Track A)")
                self._events_5k = self._load_events(TRACK_A_EVENTS)
            return self._events_5k
        if self._events_50k is None:
            logger.info("[Tier2] Loading 50000 events (Track B)")
            self._events_50k = self._load_events(TRACK_B_EVENTS)
        return self._events_50k

    # ------------------------------------------------------------------
    def _plan_track_b_windows(self) -> dict[tuple[str, str], int]:
        """Auto-select 12 dense windows (4 types × 3 severities)."""
        if self._track_b_windows is not None:
            return self._track_b_windows

        events = self._get_events("B")
        needed = len(TRACK_B_TYPES) * len(SEVERITIES)   # 12
        selected = select_dense_windows(
            events=events,
            window_minutes=WINDOW_MINUTES,
            warmup_windows=WARMUP_WINDOWS,
            n_windows=needed,
            min_baseline_events=150,
            min_spacing=3,
        )
        if len(selected) < needed:
            raise RuntimeError(
                f"Track B requires {needed} dense windows; found {len(selected)}"
            )
        selected = sorted(selected)

        mapping: dict[tuple[str, str], int] = {}
        idx = 0
        for atype in TRACK_B_TYPES:
            for sev in SEVERITIES:
                mapping[(atype, sev)] = selected[idx]
                idx += 1
        self._track_b_windows = mapping
        logger.info(f"[Tier2] Track B windows: {mapping}")
        return mapping

    # ------------------------------------------------------------------
    def _build_spec(self, spec: Tier2RunSpec) -> InjectionSpec:
        if spec.track == "A":
            target_w = spec.target_window
            preserve = False
        else:
            mapping = self._plan_track_b_windows()
            target_w = mapping[(spec.anomaly_type, spec.severity)]
            preserve = True

        kwargs = dict(
            anomaly_type=spec.anomaly_type,
            target_window=int(target_w),
            severity=spec.severity,
            preserve_volume=preserve,
            seed=spec.seed,
        )
        if spec.mode:
            kwargs["mode"] = spec.mode
        return InjectionSpec(**kwargs)

    # ------------------------------------------------------------------
    def _run_pipeline(self, events: list):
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

    def _structural_deltas(self, sna_by_w: dict, w: int) -> dict[str, float]:
        a = sna_by_w.get(w - 1)
        b = sna_by_w.get(w)
        if a is None or b is None:
            return {
                "delta_density": 0.0, "delta_avg_degree": 0.0,
                "delta_clustering": 0.0, "delta_modularity": 0.0,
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

    def _structural_effects_for_run(
        self, sna_by_w: dict, rec: InjectionRecord
    ) -> dict[str, dict[str, float]]:
        """Point anomalies: single 'target' position.
        TEMPORAL_DRIFT: 'start', 'peak', 'end' positions."""
        if rec.anomaly_type != "TEMPORAL_DRIFT":
            return {"target": self._structural_deltas(sna_by_w, rec.start_window)}

        ramp = (rec.severity_params or {}).get("ramp_windows", 0)
        peak_w = rec.start_window + max(0, int(ramp))
        return {
            "start": self._structural_deltas(sna_by_w, rec.start_window),
            "peak": self._structural_deltas(sna_by_w, peak_w),
            "end": self._structural_deltas(sna_by_w, rec.end_window),
        }

    # ------------------------------------------------------------------
    def run_one(self, spec: Tier2RunSpec) -> Tier2RunResult:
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
        if len(records) != 1:
            raise RuntimeError(f"{spec.run_id}: expected 1 record, got {len(records)}")
        rec: InjectionRecord = records[0]

        sna_by_w, fv_by_w = self._run_pipeline(injected)
        detector_scores = self._run_detectors(fv_by_w)
        structural = self._structural_effects_for_run(sna_by_w, rec)

        runtime = time.perf_counter() - t0

        return Tier2RunResult(
            run_id=spec.run_id,
            seed=spec.seed,
            track=spec.track,
            anomaly_type=spec.anomaly_type,
            severity=spec.severity,
            mode=spec.mode,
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
            sna_by_window={},   # not stored to keep memory bounded
            structural_deltas=structural,
        )

    # ------------------------------------------------------------------
    def run_all(self) -> tuple[list[Tier2RunResult], dict]:
        logger.info("=" * 100)
        logger.info(f"TIER 2 — running {len(TIER2_RUNS)} configurations")
        logger.info("=" * 100)

        results: list[Tier2RunResult] = []
        failures: list[tuple[str, str]] = []
        t0 = time.perf_counter()

        for i, spec in enumerate(TIER2_RUNS, 1):
            try:
                res = self.run_one(spec)
                results.append(res)
                if i % 10 == 0 or i == len(TIER2_RUNS):
                    logger.info(
                        f"[Tier2] {i}/{len(TIER2_RUNS)} | "
                        f"elapsed={time.perf_counter()-t0:.1f}s | last={spec.run_id}"
                    )
            except Exception as e:
                logger.exception(f"[Tier2] Run {spec.run_id} FAILED: {e}")
                failures.append((spec.run_id, str(e)))

        total_runtime = time.perf_counter() - t0
        meta = {
            "n_runs": len(results),
            "n_failures": len(failures),
            "failures": failures,
            "total_runtime_seconds": round(total_runtime, 3),
            "track_b_windows": self._track_b_windows or {},
        }
        logger.info(
            f"[Tier2] Complete: {len(results)}/{len(TIER2_RUNS)} runs "
            f"in {total_runtime:.1f}s ({len(failures)} failures)"
        )
        return results, meta

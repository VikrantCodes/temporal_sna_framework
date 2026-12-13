"""
Tier 3 Full Runner
==================
Same logic as the validated pilot runner, extended with:
    - 150 configurations
    - target_source / n_targets / no_op_reason metadata per row
    - 12 Track B dense-window selection (one per type × severity)

Uses the existing frozen MitigationEvaluator + MitigationEngine.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine
from app.features import TemporalFeatureExtractor
from app.anomaly import AnomalyEngine
from app.risk import RiskAssessor
from app.agent.action_schema import ActionDecision
from app.mitigation.evaluator import MitigationEvaluator
from app.mitigation.engine import MitigationEngine

from experiments.realistic_injector import RealisticTemporalInjector as Injector
from experiments.injector import InjectionSpec, InjectionRecord
from experiments.window_selector import select_dense_windows

from experiments.tier3.config_full import (
    FULL_CONFIGS, FullConfig, ACTIONS,
    LAMBDA_COST, ACCEPT_THRESHOLD,
    TRACK_A_EVENTS, TRACK_B_EVENTS,
    WINDOW_MINUTES, WARMUP_WINDOWS,
    TRACK_B_TYPES, SEVERITIES,
)

logger = logging.getLogger(__name__)


ACTION_TARGET_SCOPE = {
    "EDGE_DOWNWEIGHTING": 5,
    "EDGE_PRUNING": 5,
    "NODE_ACTIVITY_THROTTLING": 5,
    "SUBGRAPH_ISOLATION_SIMULATION": 30,
}


@dataclass
class EvaluationRow:
    run_id: str
    seed: int
    track: str
    anomaly_type: str
    severity: str
    injection_id: str
    window_id: int
    risk_level: str
    action: str
    baseline_score: float
    counterfactual_score: float
    reduction: float
    reduction_ratio: float
    reduction_pct: float
    edges_removed: int
    edges_reweighted: int
    edges_affected: int
    total_edges: int
    intervention_cost: float
    mitigation_score: float
    accepted: bool
    cf_evaluated: bool
    positive_reduction: bool
    negative_reduction: bool
    baseline_saturated: bool
    counterfactual_saturated: bool
    structural_delta_density: float
    structural_delta_avg_degree: float
    structural_delta_modularity: float
    structural_delta_giant_ratio: float
    # New diagnostic metadata
    target_source: str = ""
    n_targets: int = 0
    no_op_reason: str = ""

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# -----------------------------------------------------------------
def _z_saturated(event) -> bool:
    if event is None:
        return False
    pd = (event.details or {}).get("per_detector", {})
    z = pd.get("zscore", {})
    return float(z.get("score", 0.0)) >= 1.0 - 1e-9


def _edge_counts(modifications: dict) -> tuple[int, int]:
    removed = int(modifications.get("edges_removed", 0))
    modified = int(modifications.get("edges_modified", 0))
    reweighted = max(0, modified - removed)
    return removed, reweighted


def _default_params(action: str) -> dict:
    return {
        "EDGE_DOWNWEIGHTING": {"factor": 0.5},
        "EDGE_PRUNING": {"max_edges": 50},
        "NODE_ACTIVITY_THROTTLING": {"max_out_edges": 5},
        "SUBGRAPH_ISOLATION_SIMULATION": {"community_id": -1},
    }.get(action, {})


def _no_op_reason(action: str, edges_affected: int) -> str:
    if action == "NO_ACTION":
        return ""
    if edges_affected > 0:
        return ""
    if action == "SUBGRAPH_ISOLATION_SIMULATION":
        return "no cross-boundary edges"
    if action == "NODE_ACTIVITY_THROTTLING":
        return "already within activity cap"
    if action in ("EDGE_PRUNING", "EDGE_DOWNWEIGHTING"):
        return "no eligible edges"
    return "no eligible edges"


# -----------------------------------------------------------------
def _select_targets(action, snapshot, sna, fv, logger=None):
    meta = {
        "action": action,
        "target_source": None,
        "n_candidates": 0,
        "n_targets": 0,
        "community_id": None,
        "community_size": None,
    }
    if action == "NO_ACTION":
        return [], meta

    candidates: list[str] = []
    seen: set[str] = set()
    node_deltas = getattr(fv, "node_deltas", None) or {}
    for d in node_deltas.get("top_degree_increase", []):
        n = d.get("node")
        if n is None or n in seen:
            continue
        try:
            dd = float(d.get("delta_degree", 0.0))
        except (TypeError, ValueError):
            dd = 0.0
        if dd > 0.0:
            candidates.append(n)
            seen.add(n)

    if candidates:
        meta["target_source"] = "anomaly_node_deltas"
    else:
        degrees = dict(snapshot.graph.degree())
        for n, _ in sorted(degrees.items(), key=lambda x: -x[1]):
            if n not in seen:
                candidates.append(n)
                seen.add(n)
        meta["target_source"] = "degree_ranking"

    meta["n_candidates"] = len(candidates)
    if not candidates:
        return [], meta

    if action == "SUBGRAPH_ISOLATION_SIMULATION":
        top_node = candidates[0]
        cid_map: dict = {}
        communities = getattr(sna, "communities", None)
        if communities is not None:
            cid_map = getattr(communities, "node_to_community", {}) or {}
        cid = cid_map.get(top_node)
        if cid is None:
            k = min(ACTION_TARGET_SCOPE[action], len(candidates))
            targets = candidates[:k]
            meta["n_targets"] = len(targets)
            meta["community_size"] = len(targets)
            return targets, meta
        members = [n for n, c in cid_map.items() if c == cid]
        members = members[: ACTION_TARGET_SCOPE[action]]
        meta["community_id"] = int(cid)
        meta["community_size"] = len(members)
        meta["n_targets"] = len(members)
        return members, meta

    k = min(ACTION_TARGET_SCOPE[action], len(candidates))
    targets = candidates[:k]
    meta["n_targets"] = len(targets)
    return targets, meta


# -----------------------------------------------------------------
class Tier3FullRunner:
    def __init__(self, base_config: dict):
        self.base_config = base_config
        self._events_5k: Optional[list] = None
        self._events_50k: Optional[list] = None
        self._track_b_windows: Optional[dict[tuple[str, str], int]] = None

    def _load_events(self, sample_events: int) -> list:
        cfg = dict(self.base_config)
        cfg["dataset"] = dict(self.base_config["dataset"])
        cfg["dataset"]["mode"] = "sample"
        cfg["dataset"]["sample"] = dict(
            self.base_config["dataset"].get("sample", {})
        )
        cfg["dataset"]["sample"]["max_events"] = sample_events
        adapter = get_adapter(cfg["dataset"]["adapter"], cfg["dataset"])
        adapter.load()
        return list(adapter.iter_events())

    def _get_events(self, track: str) -> list:
        if track == "A":
            if self._events_5k is None:
                logger.info("[Tier3-full] Loading 5000 events (Track A)")
                self._events_5k = self._load_events(TRACK_A_EVENTS)
            return self._events_5k
        if self._events_50k is None:
            logger.info("[Tier3-full] Loading 50000 events (Track B)")
            self._events_50k = self._load_events(TRACK_B_EVENTS)
        return self._events_50k

    def _plan_track_b_windows(self) -> dict[tuple[str, str], int]:
        if self._track_b_windows is not None:
            return self._track_b_windows
        events = self._get_events("B")
        needed = len(TRACK_B_TYPES) * len(SEVERITIES)   # 12
        chosen = select_dense_windows(
            events=events,
            window_minutes=WINDOW_MINUTES,
            warmup_windows=WARMUP_WINDOWS,
            n_windows=needed,
            min_baseline_events=150,
            min_spacing=3,
        )
        if len(chosen) < needed:
            raise RuntimeError(
                f"Track B requires {needed} dense windows; got {len(chosen)}"
            )
        chosen = sorted(chosen)
        mapping: dict[tuple[str, str], int] = {}
        idx = 0
        for atype in TRACK_B_TYPES:
            for sev in SEVERITIES:
                mapping[(atype, sev)] = chosen[idx]
                idx += 1
        self._track_b_windows = mapping
        logger.info(f"[Tier3-full] Track B windows: {mapping}")
        return mapping

    def _build_sna_engine(self):
        return SNAEngine({
            "metrics": {
                "compute_path_length": False,
                "max_path_length_nodes": 500,
                "compute_betweenness": False,
                "betweenness_k": 50,
                "compute_closeness": False,
                "compute_pagerank": True,
            },
            "communities": {
                "algorithm": "louvain", "resolution": 1.0, "seed": 42,
            },
        })

    def _build_anomaly_engine(self):
        return AnomalyEngine(self.base_config.get("anomaly", {}))

    # -----------------------------------------------------------------
    def _run_single(self, cfg: FullConfig) -> list[EvaluationRow]:
        if cfg.track == "A":
            target_w = cfg.target_window
            preserve = False
        else:
            target_w = self._plan_track_b_windows()[
                (cfg.anomaly_type, cfg.severity)
            ]
            preserve = True

        events = self._get_events(cfg.track)
        spec = InjectionSpec(
            anomaly_type=cfg.anomaly_type,
            target_window=int(target_w),
            severity=cfg.severity,
            preserve_volume=preserve,
            seed=cfg.seed,
        )
        injector = Injector(
            window_minutes=WINDOW_MINUTES,
            warmup_windows=WARMUP_WINDOWS,
            seed=cfg.seed,
            volume_preservation_tolerance=0.05,
        )
        injected, records = injector.inject(list(events), [spec])
        if len(records) != 1:
            raise RuntimeError(f"{cfg.run_id}: expected 1 record")
        rec: InjectionRecord = records[0]

        cleaner = EventCleaner({"allow_self_loops": False, "deduplicate": True})
        normalizer = EventNormalizer(
            {"lowercase_nodes": True, "strip_whitespace": True}
        )
        replay = ReplayEngine({
            "window_minutes": WINDOW_MINUTES,
            "replay_speed": "fast",
            "start_time": None, "end_time": None, "max_windows": None,
        })
        builder = DynamicGraphBuilder({
            "directed": True, "weighted": True, "history_size": 24,
            "keep_cumulative_history": False,
            "track_interaction_types": True,
        })
        sna_engine = self._build_sna_engine()
        extractor = TemporalFeatureExtractor({
            "rolling_window": 20, "top_k_nodes": 10,
            "track_node_deltas": True,
        })
        anomaly_engine = self._build_anomaly_engine()
        risk_assessor = RiskAssessor(self.base_config.get("risk", {}))

        cleaned = cleaner.clean(iter(injected))
        normalized = normalizer.normalize(cleaned)
        windows = replay.replay(normalized)

        target_snap = None
        target_fv = None
        target_sna = None
        baseline_event = None
        baseline_state = None
        extractor_state_before = None
        extractor_state_after = None

        for snap in builder.build_from_windows(windows):
            sna = sna_engine.compute(snap)

            if snap.window_id == target_w:
                extractor_state_before = extractor.snapshot_state()
                baseline_state = anomaly_engine.snapshot()
                fv = extractor.extract(sna)
                baseline_event = anomaly_engine.process(fv)
                extractor_state_after = extractor.snapshot_state()
                target_snap = snap
                target_fv = fv
                target_sna = sna
                break
            else:
                fv = extractor.extract(sna)
                anomaly_engine.process(fv)

        if (
            target_snap is None
            or baseline_event is None
            or baseline_state is None
            or target_sna is None
            or extractor_state_before is None
            or extractor_state_after is None
        ):
            raise RuntimeError(f"{cfg.run_id}: window {target_w} not reached")

        risk = risk_assessor.assess(baseline_event)
        baseline_score = float(baseline_event.score)
        baseline_sat = _z_saturated(baseline_event)

        baseline_metrics = {
            "num_nodes": target_sna.network.num_nodes,
            "num_edges": target_sna.network.num_edges,
            "density": target_sna.network.density,
            "avg_degree": target_sna.network.avg_degree,
            "clustering": target_sna.network.avg_clustering,
            "modularity": target_sna.communities.modularity,
            "num_communities": target_sna.communities.num_communities,
            "giant_component_ratio": target_sna.network.giant_component_ratio,
        }
        total_edges = target_snap.graph.number_of_edges()

        mit_evaluator = MitigationEvaluator(
            sna_engine, extractor, anomaly_engine,
            {"lambda_cost": LAMBDA_COST, "accept_threshold": ACCEPT_THRESHOLD},
        )
        mit_evaluator.lambda_cost = LAMBDA_COST
        mit_evaluator.accept_threshold = ACCEPT_THRESHOLD
        mit_engine = MitigationEngine(
            mit_evaluator,
            {
                "lambda_cost": LAMBDA_COST,
                "accept_threshold": ACCEPT_THRESHOLD,
                "cf_enabled_for_risks": [
                    "low", "medium", "high", "critical",
                ],
                "max_attempts": 1,
            },
        )

        rows: list[EvaluationRow] = []

        for action in ACTIONS:
            targets, target_meta = _select_targets(
                action, target_snap, target_sna, target_fv,
            )
            decision = ActionDecision(
                window_id=target_w,
                action=action,
                targets=targets,
                parameters=_default_params(action),
                reason=f"full:{action}",
                confidence=1.0,
                source="full",
            )

            try:
                extractor.restore_state(extractor_state_before)
                mres = mit_engine.evaluate(
                    primary_decision=decision,
                    snapshot=target_snap,
                    baseline_event=baseline_event,
                    baseline_sna_metrics=baseline_metrics,
                    baseline_state=baseline_state,
                    risk=risk,
                    fallback_decisions=[],
                )
            except Exception as e:
                logger.exception(
                    f"[Tier3-full] {cfg.run_id}/{action} failed: {e}"
                )
                rows.append(self._failed_row(
                    cfg, rec, target_w, risk, baseline_score,
                    baseline_sat, total_edges, action, target_meta,
                ))
                continue
            finally:
                extractor.restore_state(extractor_state_after)

            cf_score = (
                float(mres.counterfactual_score)
                if mres.counterfactual_score is not None
                else baseline_score
            )
            reduction = (
                float(mres.reduction) if mres.reduction is not None else 0.0
            )
            reduction_ratio = (
                float(mres.reduction_ratio)
                if mres.reduction_ratio is not None else 0.0
            )
            reduction_pct = (
                float(mres.reduction_pct)
                if mres.reduction_pct is not None else 0.0
            )
            mitigation_score = (
                float(mres.mitigation_score)
                if mres.mitigation_score is not None else 0.0
            )

            mods = mres.modifications or {}
            edges_removed, edges_reweighted = _edge_counts(mods)
            edges_affected = edges_removed + edges_reweighted
            intervention_cost = (
                float(mres.intervention_cost)
                if mres.intervention_cost is not None else 0.0
            )

            no_op = _no_op_reason(action, edges_affected)

            cf_sat = False
            cf_metrics = mres.counterfactual_metrics or {}
            sd_density = sd_avg = sd_mod = sd_gc = 0.0
            if cf_metrics:
                sd_density = cf_metrics.get("density", 0.0) - baseline_metrics["density"]
                sd_avg = cf_metrics.get("avg_degree", 0.0) - baseline_metrics["avg_degree"]
                sd_mod = cf_metrics.get("modularity", 0.0) - baseline_metrics["modularity"]
                sd_gc = cf_metrics.get("giant_component_ratio", 0.0) - baseline_metrics["giant_component_ratio"]

            if action == "NO_ACTION":
                assert reduction == 0.0, f"NO_ACTION reduction != 0: {reduction}"
                assert edges_affected == 0, "NO_ACTION edges != 0"
                assert intervention_cost == 0.0, "NO_ACTION cost != 0"
                cf_sat = baseline_sat

            rows.append(EvaluationRow(
                run_id=cfg.run_id,
                seed=cfg.seed,
                track=cfg.track,
                anomaly_type=cfg.anomaly_type,
                severity=cfg.severity,
                injection_id=rec.injection_id,
                window_id=target_w,
                risk_level=risk.risk_level,
                action=action,
                baseline_score=baseline_score,
                counterfactual_score=cf_score,
                reduction=reduction,
                reduction_ratio=reduction_ratio,
                reduction_pct=reduction_pct,
                edges_removed=edges_removed,
                edges_reweighted=edges_reweighted,
                edges_affected=edges_affected,
                total_edges=total_edges,
                intervention_cost=intervention_cost,
                mitigation_score=mitigation_score,
                accepted=bool(mres.accepted),
                cf_evaluated=bool(mres.cf_evaluated),
                positive_reduction=reduction > 0.0,
                negative_reduction=reduction < 0.0,
                baseline_saturated=baseline_sat,
                counterfactual_saturated=cf_sat,
                structural_delta_density=sd_density,
                structural_delta_avg_degree=sd_avg,
                structural_delta_modularity=sd_mod,
                structural_delta_giant_ratio=sd_gc,
                target_source=target_meta.get("target_source") or "",
                n_targets=int(target_meta.get("n_targets", 0)),
                no_op_reason=no_op,
            ))

        return rows

    @staticmethod
    def _failed_row(cfg, rec, window_id, risk, baseline_score,
                    baseline_sat, total_edges, action, target_meta):
        return EvaluationRow(
            run_id=cfg.run_id, seed=cfg.seed, track=cfg.track,
            anomaly_type=cfg.anomaly_type, severity=cfg.severity,
            injection_id=rec.injection_id, window_id=window_id,
            risk_level=risk.risk_level, action=action,
            baseline_score=baseline_score,
            counterfactual_score=baseline_score,
            reduction=0.0, reduction_ratio=0.0, reduction_pct=0.0,
            edges_removed=0, edges_reweighted=0, edges_affected=0,
            total_edges=total_edges, intervention_cost=0.0,
            mitigation_score=0.0, accepted=False, cf_evaluated=False,
            positive_reduction=False, negative_reduction=False,
            baseline_saturated=baseline_sat,
            counterfactual_saturated=baseline_sat,
            structural_delta_density=0.0,
            structural_delta_avg_degree=0.0,
            structural_delta_modularity=0.0,
            structural_delta_giant_ratio=0.0,
            target_source=target_meta.get("target_source") or "",
            n_targets=int(target_meta.get("n_targets", 0)),
            no_op_reason="run_failed",
        )

    # -----------------------------------------------------------------
    def run_all(self) -> tuple[list[EvaluationRow], dict]:
        logger.info("=" * 90)
        logger.info(f"TIER 3 FULL — running {len(FULL_CONFIGS)} configs × 5 actions")
        logger.info("=" * 90)
        t0 = time.perf_counter()
        all_rows: list[EvaluationRow] = []
        n_cfg = 0

        for cfg in FULL_CONFIGS:
            try:
                rows = self._run_single(cfg)
                all_rows.extend(rows)
                n_cfg += 1
                if n_cfg % 10 == 0 or n_cfg == len(FULL_CONFIGS):
                    logger.info(
                        f"[Tier3-full] {n_cfg}/{len(FULL_CONFIGS)} configs "
                        f"| {len(all_rows)} evaluations "
                        f"| elapsed={time.perf_counter()-t0:.1f}s"
                    )
            except Exception as e:
                logger.exception(f"[Tier3-full] Config {cfg.run_id} FAILED: {e}")

        runtime = time.perf_counter() - t0
        logger.info(
            f"[Tier3-full] Completed {len(all_rows)} evaluations "
            f"from {n_cfg} configs in {runtime:.2f}s"
        )
        return all_rows, {
            "n_configurations": n_cfg,
            "n_evaluations": len(all_rows),
            "runtime_seconds": round(runtime, 3),
        }

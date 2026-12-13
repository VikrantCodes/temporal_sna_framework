"""
Pipeline
========
- Snapshot detector state before baseline
- Skip CF when not needed
- Performance counters
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Iterator

from app.ingestion import get_adapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine
from app.features import TemporalFeatureExtractor
from app.anomaly import AnomalyEngine
from app.risk import RiskAssessor
from app.agent import MonitoringAgent
from app.agent.fallback_policy import decide_fallback
from app.mitigation import MitigationEvaluator, MitigationEngine
from app.storage import Database, RepositoryBundle

logger = logging.getLogger(__name__)


@dataclass
class WindowResult:
    run_id: str
    window_id: int
    snapshot: Any
    sna: Any
    feature_vector: Any
    anomaly_event: Any
    risk: Any
    decision: Any
    fallback_decision: Any
    mitigation: Any

    def to_dict(self) -> dict:
        return {
            "type": "window_result",
            "run_id": self.run_id,
            "window_id": self.window_id,
            "sna": self.sna.to_dict(),
            "anomaly_event": self.anomaly_event.to_dict(),
            "risk": self.risk.to_dict(),
            "decision": self.decision.to_dict(),
            "mitigation": self.mitigation.to_dict(),
        }


class Pipeline:
    def __init__(self, config: dict, persist: bool = True):
        self.config = config
        self.persist = persist

        self.adapter = get_adapter(config["dataset"]["adapter"], config["dataset"])
        self.cleaner = EventCleaner(config.get("preprocessing", {}).get("cleaner", {}))
        self.normalizer = EventNormalizer(config.get("preprocessing", {}).get("normalizer", {}))
        self.replay = ReplayEngine(config.get("stream", {}))
        self.builder = DynamicGraphBuilder(config.get("graph", {}))
        self.sna_engine = SNAEngine(config.get("sna", {}))
        self.extractor = TemporalFeatureExtractor(config.get("features", {}))
        self.anomaly_engine = AnomalyEngine(config.get("anomaly", {}))
        self.risk_assessor = RiskAssessor(config.get("risk", {}))
        self.agent = MonitoringAgent(config.get("agent", {}))
        self.mit_evaluator = MitigationEvaluator(
            self.sna_engine,
            self.extractor,
            self.anomaly_engine,
            config.get("mitigation", {}),
        )
        self.mit_engine = MitigationEngine(
            self.mit_evaluator, config.get("mitigation", {})
        )

        self.db: Database | None = None
        self.repos: RepositoryBundle | None = None
        self.run_id: str | None = None

        # --- performance counters ---
        self.perf = {
            "n_windows": 0,
            "n_warmup_windows": 0,
            "n_online_windows": 0,
            "n_cf_evaluations": 0,
            "n_no_action_windows": 0,
            "n_low_risk": 0,
            "n_medium_risk": 0,
            "n_high_risk": 0,
            "n_critical_risk": 0,
            "n_sna_computations": 0,
            "total_runtime_s": 0.0,
        }

    # ------------------------------------------------------------------
    def init_storage(self) -> str | None:
        if not self.persist:
            return None
        if self.run_id is not None:
            return self.run_id
        db_cfg = self.config.get("storage", {})
        db_path = db_cfg.get("path", "data/db/sna_framework.db")
        self.db = Database(db_path)
        self.repos = RepositoryBundle(self.db)
        self.run_id = self.repos.runs.create(
            dataset=self.config["dataset"]["name"],
            config=self.config,
        )
        logger.info(f"[Pipeline] Run started: {self.run_id}")
        return self.run_id

    # ------------------------------------------------------------------
    def run(self, max_windows: int | None = None) -> Iterator[WindowResult]:
        self.init_storage()

        t_start = time.perf_counter()

        self.adapter.load()
        cleaned = self.cleaner.clean(self.adapter.iter_events())
        normalized = self.normalizer.normalize(cleaned)
        windows = self.replay.replay(normalized)

        n_windows = 0
        n_anomalies = 0
        n_accepted = 0

        try:
            for snap in self.builder.build_from_windows(windows):
                if max_windows is not None and n_windows >= max_windows:
                    break

                # --- Snapshot detector state BEFORE baseline ---
                baseline_state = self.anomaly_engine.snapshot()

                # --- Module 4: SNA (baseline) ---
                self.perf["n_sna_computations"] += 1
                sna = self.sna_engine.compute(snap)

                # --- Module 5: Features ---
                fv = self.extractor.extract(sna)

                # --- Module 6: Anomaly (updates state) ---
                event = self.anomaly_engine.process(fv)

                # --- Module 7: Risk + Agent ---
                risk = self.risk_assessor.assess(event)
                decision = self.agent.decide(event, risk, fv.node_deltas)
                fallback = decide_fallback(event, risk, fv.node_deltas)

                # --- Module 8: Mitigation (CF only when needed) ---
                baseline_metrics = self.mit_evaluator.summarise_metrics(sna)
                mitigation = self.mit_engine.evaluate(
                    primary_decision=decision,
                    snapshot=snap,
                    baseline_event=event,
                    baseline_sna_metrics=baseline_metrics,
                    baseline_state=baseline_state,
                    risk=risk,                       # NEW
                    fallback_decisions=[fallback],
                )

                # --- Persist ---
                if self.repos is not None and self.run_id is not None:
                    try:
                        self.repos.windows.insert(self.run_id, sna)
                        self.repos.features.insert(self.run_id, fv)
                        self.repos.anomalies.insert(self.run_id, event)
                        self.repos.risks.insert(self.run_id, risk)
                        self.repos.actions.insert(self.run_id, decision)
                        self.repos.mitigations.insert(self.run_id, mitigation)
                    except Exception as e:
                        logger.exception(f"[Pipeline] Persist failed: {e}")

                # --- Counters ---
                self.perf["n_windows"] += 1
                phase = (event.details or {}).get("phase", "online")
                if phase == "warmup":
                    self.perf["n_warmup_windows"] += 1
                else:
                    self.perf["n_online_windows"] += 1

                if mitigation.cf_evaluated:
                    self.perf["n_cf_evaluations"] += 1
                if decision.action == "NO_ACTION":
                    self.perf["n_no_action_windows"] += 1

                rl = risk.risk_level
                if rl == "low":
                    self.perf["n_low_risk"] += 1
                elif rl == "medium":
                    self.perf["n_medium_risk"] += 1
                elif rl == "high":
                    self.perf["n_high_risk"] += 1
                elif rl == "critical":
                    self.perf["n_critical_risk"] += 1

                n_windows += 1
                if rl in {"high", "critical"}:
                    n_anomalies += 1
                if mitigation.accepted:
                    n_accepted += 1

                yield WindowResult(
                    run_id=self.run_id or "no-persist",
                    window_id=snap.window_id,
                    snapshot=snap,
                    sna=sna,
                    feature_vector=fv,
                    anomaly_event=event,
                    risk=risk,
                    decision=decision,
                    fallback_decision=fallback,
                    mitigation=mitigation,
                )

        finally:
            self.perf["total_runtime_s"] = time.perf_counter() - t_start
            self.perf["n_sna_computations"] = self.mit_evaluator.n_sna_computations + n_windows

            if self.repos is not None and self.run_id is not None:
                self.repos.runs.finalize(
                    self.run_id, n_windows, n_anomalies, n_accepted
                )
                logger.info(
                    f"[Pipeline] Run {self.run_id} finished: "
                    f"{n_windows} windows, {n_anomalies} anomalies, "
                    f"{n_accepted} accepted mitigations"
                )

    def perf_report(self) -> dict:
        return dict(self.perf)
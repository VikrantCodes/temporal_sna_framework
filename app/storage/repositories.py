"""
Repositories
============
One class per table. Simple insert / read API.
All inserts accept the domain dataclass and convert to SQL rows.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from app.storage.database import Database
from app.sna.sna_engine import SNAFeatures
from app.features.feature_vector import FeatureVector
from app.anomaly.event import AnomalyEvent
from app.risk.risk_assessor import RiskAssessment
from app.agent.action_schema import ActionDecision
from app.mitigation.result import MitigationResult

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _j(obj: Any) -> str:
    return json.dumps(obj, default=str)


# ------------------------------------------------------------------
class RunRepository:
    def __init__(self, db: Database):
        self.db = db

    def create(self, dataset: str, config: dict) -> str:
        run_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO runs (run_id, started_at, dataset, config_json) "
            "VALUES (?, ?, ?, ?)",
            (run_id, _now(), dataset, _j(config)),
        )
        return run_id

    def finalize(self, run_id: str, n_windows: int,
                 n_anomalies: int, n_accepted: int) -> None:
        self.db.execute(
            "UPDATE runs SET finished_at=?, n_windows=?, n_anomalies=?, "
            "n_accepted=? WHERE run_id=?",
            (_now(), n_windows, n_anomalies, n_accepted, run_id),
        )

    def get(self, run_id: str) -> dict | None:
        return self.db.query_one("SELECT * FROM runs WHERE run_id=?", (run_id,))

    def latest(self) -> dict | None:
        return self.db.query_one(
            "SELECT * FROM runs ORDER BY started_at DESC LIMIT 1"
        )

    def list_recent(self, limit: int = 20) -> list[dict]:
        return self.db.query(
            "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)
        )


# ------------------------------------------------------------------
class WindowMetricsRepository:
    def __init__(self, db: Database):
        self.db = db

    def insert(self, run_id: str, sna: SNAFeatures) -> None:
        net = sna.network
        comm = sna.communities
        self.db.execute(
            """INSERT INTO window_metrics
            (run_id, window_id, start_time, end_time,
             num_nodes, num_edges, density, avg_degree, max_degree,
             num_components, giant_component_ratio, avg_clustering,
             transitivity, modularity, num_communities,
             largest_community_size, community_entropy, avg_edge_weight)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id, sna.window_id,
                sna.start_time.isoformat(), sna.end_time.isoformat(),
                net.num_nodes, net.num_edges, net.density, net.avg_degree,
                net.max_degree, net.num_components, net.giant_component_ratio,
                net.avg_clustering, net.transitivity,
                comm.modularity, comm.num_communities,
                comm.largest_community_size, comm.community_size_entropy,
                net.avg_edge_weight,
            ),
        )

    def get_recent(self, run_id: str, limit: int = 100) -> list[dict]:
        return self.db.query(
            "SELECT * FROM window_metrics WHERE run_id=? "
            "ORDER BY window_id DESC LIMIT ?",
            (run_id, limit),
        )


# ------------------------------------------------------------------
class FeatureVectorRepository:
    def __init__(self, db: Database):
        self.db = db

    def insert(self, run_id: str, fv: FeatureVector) -> None:
        self.db.execute(
            "INSERT INTO feature_vectors (run_id, window_id, scalars_json, node_deltas_json) "
            "VALUES (?,?,?,?)",
            (run_id, fv.window_id, _j(fv.scalars), _j(fv.node_deltas)),
        )


# ------------------------------------------------------------------
class AnomalyEventRepository:
    def __init__(self, db: Database):
        self.db = db

    def insert(self, run_id: str, e: AnomalyEvent) -> None:
        self.db.execute(
            """INSERT INTO anomaly_events
            (run_id, anomaly_id, window_id, score, level, risk,
             sources_json, top_features_json, details_json)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (run_id, e.anomaly_id, e.window_id, e.score, e.level, e.risk,
             _j(e.sources), _j(e.top_features), _j(e.details)),
        )

    def get_recent(self, run_id: str, limit: int = 50) -> list[dict]:
        return self.db.query(
            "SELECT * FROM anomaly_events WHERE run_id=? "
            "ORDER BY window_id DESC LIMIT ?",
            (run_id, limit),
        )


# ------------------------------------------------------------------
class RiskRepository:
    def __init__(self, db: Database):
        self.db = db

    def insert(self, run_id: str, r: RiskAssessment) -> None:
        self.db.execute(
            """INSERT INTO risk_assessments
            (run_id, window_id, anomaly_id, risk_score, risk_level,
             persistence, n_sources, factors_json, explanation)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (run_id, r.window_id, r.anomaly_id, r.risk_score, r.risk_level,
             r.persistence, r.n_sources, _j(r.factors), r.explanation),
        )


# ------------------------------------------------------------------
class ActionDecisionRepository:
    def __init__(self, db: Database):
        self.db = db

    def insert(self, run_id: str, d: ActionDecision) -> None:
        self.db.execute(
            """INSERT INTO action_decisions
            (run_id, window_id, action, targets_json, params_json,
             reason, confidence, source)
            VALUES (?,?,?,?,?,?,?,?)""",
            (run_id, d.window_id, d.action, _j(d.targets), _j(d.parameters),
             d.reason, d.confidence, d.source),
        )


# ------------------------------------------------------------------
class MitigationRepository:
    def __init__(self, db: Database):
        self.db = db

    def insert(self, run_id: str, m: MitigationResult) -> None:
        self.db.execute(
            """INSERT INTO mitigation_results
            (run_id, window_id, action, accepted, baseline_score,
             counterfactual_score, reduction, reduction_ratio,
             intervention_cost, mitigation_score,
             modifications_json, tried_actions_json, source, reason)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, m.window_id, m.action, int(m.accepted),
             m.baseline_score, m.counterfactual_score, m.reduction,
             m.reduction_ratio, m.intervention_cost, m.mitigation_score,
             _j(m.modifications), _j(m.tried_actions), m.source, m.reason),
        )

    def get_recent(self, run_id: str, limit: int = 50) -> list[dict]:
        return self.db.query(
            "SELECT * FROM mitigation_results WHERE run_id=? "
            "ORDER BY window_id DESC LIMIT ?",
            (run_id, limit),
        )


# ------------------------------------------------------------------
class RepositoryBundle:
    """One-stop shop for all repositories."""
    def __init__(self, db: Database):
        self.db = db
        self.runs = RunRepository(db)
        self.windows = WindowMetricsRepository(db)
        self.features = FeatureVectorRepository(db)
        self.anomalies = AnomalyEventRepository(db)
        self.risks = RiskRepository(db)
        self.actions = ActionDecisionRepository(db)
        self.mitigations = MitigationRepository(db)
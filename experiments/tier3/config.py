"""
Tier 3 Pilot Configuration
==========================
10 injection configurations × 5 actions = 50 evaluations.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


TRACK_A_EVENTS = 5000
TRACK_B_EVENTS = 50000
WINDOW_MINUTES = 15
WARMUP_WINDOWS = 22

LAMBDA_COST = 0.5
ACCEPT_THRESHOLD = 0.05

ACTIONS = [
    "NO_ACTION",
    "EDGE_DOWNWEIGHTING",
    "EDGE_PRUNING",
    "NODE_ACTIVITY_THROTTLING",
    "SUBGRAPH_ISOLATION_SIMULATION",
]

TRACK_A_TARGETS = {
    "NODE_ACTIVITY_BURST": 35,
    "EDGE_BURST": 45,
    "COORDINATED_GROUP": 55,
    "COMMUNITY_PERTURBATION": 65,
    "TEMPORAL_DRIFT": 90,
    "NETWORK_STRUCTURAL_CHANGE": 75,
}


@dataclass
class PilotConfig:
    run_id: str
    track: str
    anomaly_type: str
    severity: str = "medium"
    seed: int = 42
    target_window: Optional[int] = None


def _build() -> list[PilotConfig]:
    cfgs: list[PilotConfig] = []

    # Track A — 6 configs
    for atype in [
        "NODE_ACTIVITY_BURST",
        "EDGE_BURST",
        "COORDINATED_GROUP",
        "COMMUNITY_PERTURBATION",
        "TEMPORAL_DRIFT",
        "NETWORK_STRUCTURAL_CHANGE",
    ]:
        cfgs.append(PilotConfig(
            run_id=f"A_{atype}_med_s42",
            track="A",
            anomaly_type=atype,
            target_window=TRACK_A_TARGETS[atype],
        ))

    # Track B — 4 configs
    for atype in [
        "EDGE_BURST",
        "COORDINATED_GROUP",
        "COMMUNITY_PERTURBATION",
        "NETWORK_STRUCTURAL_CHANGE",
    ]:
        cfgs.append(PilotConfig(
            run_id=f"B_{atype}_med_s42",
            track="B",
            anomaly_type=atype,
            target_window=None,   # auto-select dense
        ))

    return cfgs


PILOT_CONFIGS = _build()
assert len(PILOT_CONFIGS) == 10, f"Expected 10 configs, got {len(PILOT_CONFIGS)}"
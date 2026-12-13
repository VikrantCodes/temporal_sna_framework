"""
Tier 3 Full Configuration
=========================
150 injection configurations × 5 actions = 750 evaluations.

Track A: 6 types × 3 severities × 5 seeds = 90
Track B: 4 types × 3 severities × 5 seeds = 60
Total: 150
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

SEVERITIES = ["low", "medium", "high"]
SEEDS = [42, 100, 200, 300, 400]

TRACK_A_TYPES = [
    "NODE_ACTIVITY_BURST",
    "EDGE_BURST",
    "COORDINATED_GROUP",
    "COMMUNITY_PERTURBATION",
    "TEMPORAL_DRIFT",
    "NETWORK_STRUCTURAL_CHANGE",
]

TRACK_B_TYPES = [
    "EDGE_BURST",
    "COORDINATED_GROUP",
    "COMMUNITY_PERTURBATION",
    "NETWORK_STRUCTURAL_CHANGE",
]

TRACK_A_TARGETS = {
    "NODE_ACTIVITY_BURST": 35,
    "EDGE_BURST": 45,
    "COORDINATED_GROUP": 55,
    "COMMUNITY_PERTURBATION": 65,
    "TEMPORAL_DRIFT": 90,
    "NETWORK_STRUCTURAL_CHANGE": 75,
}

TYPE_SHORT = {
    "NODE_ACTIVITY_BURST": "NODE",
    "EDGE_BURST": "EDGE",
    "COORDINATED_GROUP": "COORD",
    "COMMUNITY_PERTURBATION": "COMM",
    "TEMPORAL_DRIFT": "DRIFT",
    "NETWORK_STRUCTURAL_CHANGE": "NET",
}


@dataclass
class FullConfig:
    run_id: str
    track: str
    anomaly_type: str
    severity: str
    seed: int
    target_window: Optional[int] = None


def _build() -> list[FullConfig]:
    cfgs: list[FullConfig] = []

    # Track A: 6 types × 3 severities × 5 seeds = 90
    for atype in TRACK_A_TYPES:
        short = TYPE_SHORT[atype]
        for sev in SEVERITIES:
            for seed in SEEDS:
                cfgs.append(FullConfig(
                    run_id=f"A_{short}_{sev}_s{seed}",
                    track="A",
                    anomaly_type=atype,
                    severity=sev,
                    seed=seed,
                    target_window=TRACK_A_TARGETS[atype],
                ))

    # Track B: 4 types × 3 severities × 5 seeds = 60
    for atype in TRACK_B_TYPES:
        short = TYPE_SHORT[atype]
        for sev in SEVERITIES:
            for seed in SEEDS:
                cfgs.append(FullConfig(
                    run_id=f"B_{short}_{sev}_s{seed}",
                    track="B",
                    anomaly_type=atype,
                    severity=sev,
                    seed=seed,
                    target_window=None,   # auto-selected
                ))

    return cfgs


FULL_CONFIGS = _build()
assert len(FULL_CONFIGS) == 150, f"Expected 150 configs, got {len(FULL_CONFIGS)}"
assert sum(1 for c in FULL_CONFIGS if c.track == "A") == 90
assert sum(1 for c in FULL_CONFIGS if c.track == "B") == 60
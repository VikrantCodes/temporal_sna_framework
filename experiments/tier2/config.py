"""
Tier 2 Configuration
====================
Declares the 150-run experiment as data.

Frozen design §3, §5, §10, §11.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# ---------------- Frozen constants ----------------

TRACK_A_EVENTS = 5000
TRACK_B_EVENTS = 50000

WINDOW_MINUTES = 15
WARMUP_WINDOWS = 22
TOLERANCE = 2
VP_TOLERANCE = 0.05

THRESHOLDS = [0.40, 0.60, 0.80]
DETECTORS = ["volume", "sna", "zscore", "ewma", "fusion"]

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

# Track A fixed target windows (must be > warmup + margin)
TRACK_A_TARGET_WINDOWS = {
    "NODE_ACTIVITY_BURST": 35,
    "EDGE_BURST": 45,
    "COORDINATED_GROUP": 55,
    "COMMUNITY_PERTURBATION": 65,
    "NETWORK_STRUCTURAL_CHANGE": 75,
    "TEMPORAL_DRIFT": 90,   # ramp+persist stays within ~119 windows
}

# Community perturbation / network structural change use their default modes
DEFAULT_MODES = {
    "COMMUNITY_PERTURBATION": "densify",
    "NETWORK_STRUCTURAL_CHANGE": "hub",
}

# Short names for run_id generation
TYPE_SHORT = {
    "NODE_ACTIVITY_BURST": "NODE",
    "EDGE_BURST": "EDGE",
    "COORDINATED_GROUP": "COORD",
    "COMMUNITY_PERTURBATION": "COMM",
    "TEMPORAL_DRIFT": "DRIFT",
    "NETWORK_STRUCTURAL_CHANGE": "NET",
}


@dataclass
class Tier2RunSpec:
    run_id: str
    seed: int
    track: str
    anomaly_type: str
    severity: str
    target_window: Optional[int] = None   # None = auto-select (Track B)
    mode: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "track": self.track,
            "anomaly_type": self.anomaly_type,
            "severity": self.severity,
            "target_window": self.target_window,
            "mode": self.mode,
        }


def _build_tier2_runs() -> list[Tier2RunSpec]:
    runs: list[Tier2RunSpec] = []

    # Track A — all 6 types × 3 severities × 5 seeds = 90
    for atype in TRACK_A_TYPES:
        for sev in SEVERITIES:
            for seed in SEEDS:
                short = TYPE_SHORT[atype]
                runs.append(Tier2RunSpec(
                    run_id=f"A_{short}_{sev[:3]}_s{seed}",
                    seed=seed,
                    track="A",
                    anomaly_type=atype,
                    severity=sev,
                    target_window=TRACK_A_TARGET_WINDOWS[atype],
                    mode=DEFAULT_MODES.get(atype),
                ))

    # Track B — 4 types × 3 severities × 5 seeds = 60
    for atype in TRACK_B_TYPES:
        for sev in SEVERITIES:
            for seed in SEEDS:
                short = TYPE_SHORT[atype]
                runs.append(Tier2RunSpec(
                    run_id=f"B_{short}_{sev[:3]}_s{seed}",
                    seed=seed,
                    track="B",
                    anomaly_type=atype,
                    severity=sev,
                    target_window=None,     # auto-selected
                    mode=DEFAULT_MODES.get(atype),
                ))

    return runs


TIER2_RUNS: list[Tier2RunSpec] = _build_tier2_runs()

assert len(TIER2_RUNS) == 150, f"Tier 2 must contain 150 runs, got {len(TIER2_RUNS)}"

TRACK_A_RUNS = [r for r in TIER2_RUNS if r.track == "A"]
TRACK_B_RUNS = [r for r in TIER2_RUNS if r.track == "B"]
assert len(TRACK_A_RUNS) == 90
assert len(TRACK_B_RUNS) == 60
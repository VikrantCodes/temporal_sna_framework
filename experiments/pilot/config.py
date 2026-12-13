"""
Pilot Configuration
===================
Declares the 8 pilot runs as data.

Frozen design §3, §5, §10, §12.

Constraints (from user):
    - EDGE_BURST + COORDINATED_GROUP only
    - MEDIUM severity only
    - Track A (5K) + Track B (50K)
    - Seeds 42 and 100
    - Thresholds: 0.40, 0.60, 0.80 (post-hoc)
    - One injection per run
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# ---------------- Frozen constants ----------------

TRACK_A_EVENTS = 5000
TRACK_B_EVENTS = 50000

WINDOW_MINUTES = 15
WARMUP_WINDOWS = 22
TOLERANCE = 2                     # ±2 windows for point anomalies

PILOT_THRESHOLDS = [0.40, 0.60, 0.80]

PILOT_DETECTORS = ["volume", "sna", "zscore", "ewma", "fusion"]

PILOT_ANOMALY_TYPES = ["EDGE_BURST", "COORDINATED_GROUP"]
PILOT_SEVERITY = "medium"
PILOT_SEEDS = [42, 100]

VP_TOLERANCE = 0.05               # volume-preservation tolerance

# Fixed target windows for Track A (must be > warmup + margin)
TRACK_A_TARGET_WINDOWS = {
    "EDGE_BURST": 40,
    "COORDINATED_GROUP": 60,
}

# Track B uses auto-selected dense windows (deterministic, no seed dependency)


# ---------------- Run spec ----------------

@dataclass
class PilotRunSpec:
    run_id: str
    seed: int
    track: str                    # "A" or "B"
    anomaly_type: str             # "EDGE_BURST" or "COORDINATED_GROUP"
    severity: str = "medium"
    target_window: Optional[int] = None    # None => auto-select (Track B only)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "track": self.track,
            "anomaly_type": self.anomaly_type,
            "severity": self.severity,
            "target_window": self.target_window,
        }


# ---------------- 8-run pilot spec ----------------

def _build_pilot_runs() -> list[PilotRunSpec]:
    runs: list[PilotRunSpec] = []
    for atype in PILOT_ANOMALY_TYPES:
        short = "EDGE" if atype == "EDGE_BURST" else "COORD"
        # Track A
        for seed in PILOT_SEEDS:
            runs.append(PilotRunSpec(
                run_id=f"A_{short}_s{seed}",
                seed=seed,
                track="A",
                anomaly_type=atype,
                target_window=TRACK_A_TARGET_WINDOWS[atype],
            ))
        # Track B
        for seed in PILOT_SEEDS:
            runs.append(PilotRunSpec(
                run_id=f"B_{short}_s{seed}",
                seed=seed,
                track="B",
                anomaly_type=atype,
                target_window=None,
            ))
    return runs


PILOT_RUNS: list[PilotRunSpec] = _build_pilot_runs()

assert len(PILOT_RUNS) == 8, f"Pilot must contain 8 runs, got {len(PILOT_RUNS)}"
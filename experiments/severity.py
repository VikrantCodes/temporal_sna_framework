"""
Severity Mapping (Calibrated)
=============================
Maps LOW/MEDIUM/HIGH to concrete, measurable injection parameters.

Calibration target (total injected events):
    LOW    ≈ 50
    MEDIUM ≈ 150
    HIGH   ≈ 400

TEMPORAL_DRIFT is calibrated so its TOTAL injected events across
ramp + persist matches the same order of magnitude as the other types.
"""

from __future__ import annotations


SEVERITY_PARAMS: dict[str, dict[str, dict]] = {

    # --- point anomaly ---
    "NODE_ACTIVITY_BURST": {
        "low":    {"n_events": 50,  "n_nodes": 2,  "duration_windows": 1},
        "medium": {"n_events": 150, "n_nodes": 4,  "duration_windows": 1},
        "high":   {"n_events": 400, "n_nodes": 8,  "duration_windows": 1},
    },

    # --- point/edge anomaly ---
    "EDGE_BURST": {
        "low":    {"n_events": 50,  "duration_windows": 1},
        "medium": {"n_events": 150, "duration_windows": 1},
        "high":   {"n_events": 400, "duration_windows": 1},
    },

    # --- collective anomaly ---
    "COORDINATED_GROUP": {
        "low":    {"n_events": 50,  "n_nodes": 4,  "duration_windows": 1},
        "medium": {"n_events": 150, "n_nodes": 6,  "duration_windows": 1},
        "high":   {"n_events": 400, "n_nodes": 10, "duration_windows": 1},
    },

    # --- collective anomaly ---
    "COMMUNITY_PERTURBATION": {
        "low":    {"n_events": 50,  "n_nodes": 5,  "fraction": 0.05, "duration_windows": 1},
        "medium": {"n_events": 150, "n_nodes": 10, "fraction": 0.15, "duration_windows": 1},
        "high":   {"n_events": 400, "n_nodes": 20, "fraction": 0.30, "duration_windows": 1},
    },

    # --- dynamic anomaly (CALIBRATED) ---
    # Total events ≈ sum_{i=1..ramp} epw*i + epw*ramp*persist
    # low    : 4+8+12 + 12*1                ≈ 36
    # medium : 6+12+18+24+30 + 30*2         ≈ 150
    # high   : 8+16+24+32+40+48+56+64 + 64*3 ≈ 480
    "TEMPORAL_DRIFT": {
        "low":    {"ramp_windows": 3, "events_per_window": 4, "persist_windows": 1},
        "medium": {"ramp_windows": 5, "events_per_window": 6, "persist_windows": 2},
        "high":   {"ramp_windows": 8, "events_per_window": 8, "persist_windows": 3},
    },

    # --- dynamic / network-level anomaly ---
    "NETWORK_STRUCTURAL_CHANGE": {
        "low":    {"n_events": 50,  "fraction": 0.05, "duration_windows": 1},
        "medium": {"n_events": 150, "fraction": 0.15, "duration_windows": 1},
        "high":   {"n_events": 400, "fraction": 0.30, "duration_windows": 1},
    },

    # Additional graph anomaly families (structural proxies; no identity/content claim).
    "STAR_PATTERN": {
        "low": {"n_events": 40, "n_nodes": 5, "duration_windows": 1},
        "medium": {"n_events": 100, "n_nodes": 10, "duration_windows": 1},
        "high": {"n_events": 250, "n_nodes": 20, "duration_windows": 1},
    },
    "BRIDGE_NODE": {
        "low": {"n_events": 30, "n_nodes": 4, "duration_windows": 1},
        "medium": {"n_events": 80, "n_nodes": 8, "duration_windows": 1},
        "high": {"n_events": 180, "n_nodes": 16, "duration_windows": 1},
    },
    "CASCADE_SHAPE": {
        "low": {"n_events": 30, "n_nodes": 6, "duration_windows": 1},
        "medium": {"n_events": 80, "n_nodes": 12, "duration_windows": 1},
        "high": {"n_events": 180, "n_nodes": 24, "duration_windows": 1},
    },
    "SOCKPUPPET_CLUSTER": {
        "low": {"n_events": 30, "n_nodes": 4, "duration_windows": 1},
        "medium": {"n_events": 80, "n_nodes": 8, "duration_windows": 1},
        "high": {"n_events": 180, "n_nodes": 16, "duration_windows": 1},
    },
}


def get_severity_params(anomaly_type: str, severity: str) -> dict:
    if anomaly_type not in SEVERITY_PARAMS:
        raise KeyError(f"Unknown anomaly_type: {anomaly_type}")
    if severity not in SEVERITY_PARAMS[anomaly_type]:
        raise KeyError(f"Unknown severity '{severity}' for {anomaly_type}")
    return dict(SEVERITY_PARAMS[anomaly_type][severity])
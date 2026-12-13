"""Derive and audit temporal guards for research-only experiments.

The frozen production pipeline is untouched. This guard protects benchmark split
boundaries against the forward support of rolling features and sequence models.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any


def temporal_support(config: dict[str, Any]) -> dict[str, int]:
    features = config.get("features", {}) or {}
    models = config.get("models", {}) or {}
    rolling = max(1, int(features.get("rolling_window", 20)))
    enabled_sequences = [
        max(1, int(model_cfg.get("seq_len", 1)))
        for model_cfg in models.values()
        if isinstance(model_cfg, dict) and model_cfg.get("enabled", True)
        and model_cfg.get("seq_len") is not None
    ]
    max_sequence = max(enabled_sequences, default=1)
    # An event can remain in a rolling feature for `rolling` windows; a sequence
    # model can still consume the last affected feature for seq_len-1 later
    # outputs. Add one extra boundary window so the first window of the next
    # partition cannot consume that affected value.
    minimum_guard = rolling + max_sequence
    return {
        "rolling_window": rolling,
        "max_enabled_sequence_length": max_sequence,
        "max_forward_support_after_injection": rolling + max_sequence - 1,
        "minimum_split_guard_windows": minimum_guard,
    }


def prepare_benchmark_config(
    benchmark_cfg: dict[str, Any],
    *,
    full_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy benchmark config and raise its guard to the detected minimum."""
    prepared = deepcopy(benchmark_cfg)
    protocol = prepared.setdefault("protocol", {})
    support = temporal_support(full_config)
    configured = max(0, int(protocol.get("guard_windows", 0)))
    effective = max(configured, support["minimum_split_guard_windows"])
    protocol["configured_guard_windows"] = configured
    protocol["guard_windows"] = effective
    protocol["temporal_support"] = support
    return prepared, {
        "status": "passed" if effective >= support["minimum_split_guard_windows"] else "failed",
        "configured_guard_windows": configured,
        "effective_guard_windows": effective,
        **support,
        "reason": "guard covers rolling-feature and model-sequence forward support",
    }


def annotate_recovery_windows(
    annotations: list[dict[str, Any]],
    injection_records: list[dict[str, Any]],
    *,
    tolerance: int,
    forward_support: int,
) -> list[dict[str, Any]]:
    """Mark post-injection recovery windows without relabelling them anomalous.

    Recovery windows remain label 0 for operational false-alarm accounting, but
    receive explicit metadata so recovery-related alert burden can be reported
    separately. The positive tolerance interval remains authoritative.
    """
    recovery_rows: list[dict[str, Any]] = []
    n = len(annotations)
    for rec in injection_records:
        end = int(rec["end_window"])
        start = max(0, end + int(tolerance) + 1)
        stop = min(n - 1, end + int(forward_support))
        for wid in range(start, stop + 1):
            row = annotations[wid]
            # Do not mark a window recovery if another anomaly labels it positive.
            if int(row.get("positive", 0)) != 0:
                continue
            row["recovery"] = True
            row.setdefault("recovery_for_ids", [])
            row.setdefault("recovery_for_families", [])
            if rec.get("injection_id") not in row["recovery_for_ids"]:
                row["recovery_for_ids"].append(rec.get("injection_id"))
            if rec.get("anomaly_type") not in row["recovery_for_families"]:
                row["recovery_for_families"].append(rec.get("anomaly_type"))
            recovery_rows.append({
                "window_id": int(wid),
                "recovery_for_injection_id": rec.get("injection_id"),
                "recovery_for_family": rec.get("anomaly_type"),
                "injection_end_window": end,
                "recovery_horizon_windows": int(forward_support),
                "label_remains_clean": True,
            })
    return recovery_rows

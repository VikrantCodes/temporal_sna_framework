"""Recovery-aware diagnostic roles and evaluation for temporal anomaly benchmarks.

This is an additive research evaluator. It does not alter labels, thresholds,
model predictions, or frozen production behavior. It creates a separate view
that distinguishes stable-clean windows from post-injection recovery windows
and active episodes that overlap a preceding episode's temporal support.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

import numpy as np
import pandas as pd

from app.research.evaluation import evaluate_alerts, evaluate_scores

ROLE_STABLE_CLEAN = "stable_clean"
ROLE_ACTIVE = "active_anomaly"
ROLE_RECOVERY_ONLY = "recovery_only"
ROLE_ACTIVE_DURING_RECOVERY = "active_with_prior_recovery"
ROLE_UNKNOWN = "unknown"


def build_temporal_window_roles(
    annotations: list[dict[str, Any]],
    injection_records: list[dict[str, Any]],
    *,
    tolerance: int,
    forward_support: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build a per-window role table and a table of active/recovery overlaps.

    Recovery support is marked independently of the operational binary label.
    Therefore, if support from an earlier event overlaps a later active episode,
    that window is classified as ``active_with_prior_recovery`` rather than
    silently treated as recovery-only or stable-clean.
    """
    n = len(annotations)
    recovery_ids: list[list[str]] = [[] for _ in range(n)]
    recovery_families: list[list[str]] = [[] for _ in range(n)]
    recovery_source_intervals: list[dict[str, Any]] = []
    tolerance = max(0, int(tolerance))
    forward_support = max(0, int(forward_support))

    for rec in injection_records:
        try:
            end = int(rec["end_window"])
        except (KeyError, TypeError, ValueError):
            continue
        start_support = max(0, end + tolerance + 1)
        end_support = min(n - 1, end + forward_support)
        if end_support < start_support:
            continue
        iid = str(rec.get("injection_id", ""))
        family = str(rec.get("anomaly_type", "UNKNOWN"))
        recovery_source_intervals.append({
            "injection_id": iid,
            "anomaly_type": family,
            "partition": str(rec.get("partition", "unknown")),
            "injection_end_window": end,
            "recovery_start_window": start_support,
            "recovery_end_window": end_support,
        })
        for wid in range(start_support, end_support + 1):
            if iid and iid not in recovery_ids[wid]:
                recovery_ids[wid].append(iid)
            if family and family not in recovery_families[wid]:
                recovery_families[wid].append(family)

    role_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    recovery_annotation_mismatches: list[int] = []

    for wid, ann in enumerate(annotations):
        active_types = sorted({str(x) for x in ann.get("anomaly_types", []) if str(x)})
        # Preserve global binary-positive labels even for externally supplied
        # labels that do not provide family names.
        active = bool(int(ann.get("positive", 0))) or bool(active_types)
        has_prior_recovery = bool(recovery_ids[wid])
        if active and has_prior_recovery:
            role = ROLE_ACTIVE_DURING_RECOVERY
        elif active:
            role = ROLE_ACTIVE
        elif has_prior_recovery:
            role = ROLE_RECOVERY_ONLY
        elif ann.get("positive", 0) == 0:
            role = ROLE_STABLE_CLEAN
        else:
            role = ROLE_UNKNOWN
        counts[role] += 1
        annotation_recovery = bool(ann.get("recovery", False))
        # Existing annotation logic intentionally marks only recovery-only
        # windows. A mismatch is diagnostic; do not rewrite original labels.
        if annotation_recovery != (role == ROLE_RECOVERY_ONLY):
            recovery_annotation_mismatches.append(wid)

        row = {
            "window_id": int(wid),
            "temporal_role": role,
            "positive_label": int(bool(ann.get("positive", 0))),
            "active_anomaly_families": ";".join(active_types),
            "prior_recovery_families": ";".join(sorted(recovery_families[wid])),
            "prior_recovery_injection_ids": ";".join(sorted(recovery_ids[wid])),
            "prior_recovery_source_count": int(len(recovery_ids[wid])),
            "is_stable_clean_control": role == ROLE_STABLE_CLEAN,
            "is_active_episode_uncontaminated_by_prior_recovery": role == ROLE_ACTIVE,
            "is_recovery_only": role == ROLE_RECOVERY_ONLY,
            "is_active_during_prior_recovery": role == ROLE_ACTIVE_DURING_RECOVERY,
        }
        role_rows.append(row)
        if role == ROLE_ACTIVE_DURING_RECOVERY:
            overlap_rows.append({
                "window_id": int(wid),
                "active_anomaly_families": ";".join(active_types),
                "prior_recovery_families": ";".join(sorted(recovery_families[wid])),
                "prior_recovery_injection_ids": ";".join(sorted(recovery_ids[wid])),
                "prior_recovery_source_count": int(len(recovery_ids[wid])),
            })

    role_frame = pd.DataFrame(role_rows)
    overlap_frame = pd.DataFrame(overlap_rows, columns=[
        "window_id", "active_anomaly_families", "prior_recovery_families",
        "prior_recovery_injection_ids", "prior_recovery_source_count",
    ])
    audit = {
        "status": "passed" if not recovery_annotation_mismatches else "warning_annotation_role_mismatch",
        "window_count": int(n),
        "tolerance_windows": tolerance,
        "forward_support_windows": forward_support,
        "role_counts": {k: int(v) for k, v in sorted(counts.items())},
        "active_recovery_overlap_windows_n": int(len(overlap_frame)),
        "recovery_support_intervals_n": int(len(recovery_source_intervals)),
        "recovery_annotation_mismatches_n": int(len(recovery_annotation_mismatches)),
        "recovery_annotation_mismatch_window_ids": recovery_annotation_mismatches[:100],
        "recovery_support_intervals": recovery_source_intervals,
        "interpretation": (
            "Recovery-only windows remain operational negatives in the original metrics. "
            "The recovery-adjusted diagnostic excludes recovery-only windows and active "
            "episodes whose temporal support overlaps a prior injection. Neither view "
            "rewrites the original benchmark labels."
        ),
    }
    return role_frame, overlap_frame, audit


def _finite_selected(scores: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return idx[np.isfinite(scores[idx])]


def recovery_adjusted_family_metrics(
    scores: Iterable[float],
    labels: Iterable[float],
    annotations: list[dict[str, Any]],
    role_frame: pd.DataFrame,
    split_indices: Iterable[int],
    *,
    threshold: float | None = None,
    alerts: Iterable[int] | None = None,
) -> list[dict[str, Any]]:
    """One-family-vs-stable-clean ranking, excluding recovery-contaminated rows.

    Positives are active windows for the target family with no preceding episode
    recovery support. Negatives are stable-clean windows only. Other-family
    active windows, recovery-only windows, and active/recovery overlap windows
    are excluded. Original threshold choices are preserved; this is a distinct
    diagnostic, not a new threshold-selection protocol.
    """
    score_arr = np.asarray(list(scores), dtype=float)
    label_arr = np.asarray(list(labels), dtype=float)
    alert_arr = None if alerts is None else np.asarray(list(alerts), dtype=float)
    role_names = role_frame["temporal_role"].astype(str).tolist()
    if len(score_arr) != len(annotations) or len(label_arr) != len(annotations) or len(role_names) != len(annotations):
        raise ValueError("scores, labels, annotations, and roles must have the same full-window length")
    if alert_arr is not None and len(alert_arr) != len(annotations):
        raise ValueError("alerts must align with the full-window annotation vector")
    idx = np.asarray(list(split_indices), dtype=int)
    if len(idx) and (idx.min() < 0 or idx.max() >= len(score_arr)):
        raise ValueError("split indices are outside score bounds")
    families = sorted({str(f) for ann in annotations for f in ann.get("anomaly_types", [])})
    rows: list[dict[str, Any]] = []

    for family in families:
        pos_all = np.asarray([
            int(i) for i in idx
            if family in {str(x) for x in annotations[int(i)].get("anomaly_types", [])}
            and role_names[int(i)] == ROLE_ACTIVE
        ], dtype=int)
        clean_all = np.asarray([
            int(i) for i in idx
            if label_arr[int(i)] == 0 and role_names[int(i)] == ROLE_STABLE_CLEAN
        ], dtype=int)
        selected = np.concatenate([pos_all, clean_all])
        selected = _finite_selected(score_arr, selected)
        pos_set = set(pos_all.tolist())
        y = np.asarray([1 if int(i) in pos_set else 0 for i in selected], dtype=int)
        if alert_arr is None:
            metrics = evaluate_scores(score_arr[selected], y, threshold=threshold)
        else:
            finite_alerts = alert_arr[selected]
            metrics = evaluate_alerts(finite_alerts, y, score_arr[selected])
        idx_set = set(idx.tolist())
        metrics.update({
            "anomaly_type": family,
            "n_isolated_positive_windows": int(sum(1 for i in pos_all if np.isfinite(score_arr[i]))),
            "n_stable_clean_negative_windows": int(sum(1 for i in clean_all if np.isfinite(score_arr[i]))),
            "n_recovery_only_excluded": int(sum(1 for i in idx_set if role_names[i] == ROLE_RECOVERY_ONLY)),
            "n_active_recovery_overlap_excluded": int(sum(1 for i in idx_set if role_names[i] == ROLE_ACTIVE_DURING_RECOVERY and family in {str(x) for x in annotations[i].get("anomaly_types", [])})),
            "n_other_active_family_windows_excluded": int(sum(1 for i in idx_set if label_arr[i] == 1 and family not in {str(x) for x in annotations[i].get("anomaly_types", [])})),
            "negative_definition": "stable_clean_only",
            "positive_definition": "target_family_active_not_overlapping_prior_recovery",
        })
        rows.append(metrics)
    return rows


def recovery_aware_operating_rates(
    detector: str,
    alerts: Iterable[int],
    role_frame: pd.DataFrame,
    split_indices: Iterable[int],
    *,
    split: str,
) -> list[dict[str, Any]]:
    """Alert rates by mutually exclusive temporal role for each detector/split."""
    alert_arr = np.asarray(list(alerts), dtype=int)
    if len(alert_arr) != len(role_frame):
        raise ValueError("alerts and role table must have equal length")
    idx = np.asarray(list(split_indices), dtype=int)
    roles = role_frame["temporal_role"].astype(str).to_numpy()
    out: list[dict[str, Any]] = []
    for role in (ROLE_STABLE_CLEAN, ROLE_ACTIVE, ROLE_RECOVERY_ONLY, ROLE_ACTIVE_DURING_RECOVERY, ROLE_UNKNOWN):
        selected = idx[roles[idx] == role]
        if len(selected) == 0:
            continue
        out.append({
            "split": str(split),
            "detector": str(detector),
            "temporal_role": role,
            "windows_n": int(len(selected)),
            "alerts_n": int(np.sum(alert_arr[selected])),
            "alert_rate": float(np.mean(alert_arr[selected])),
        })
    return out


def recovery_adjusted_overall_metrics(
    scores: Iterable[float],
    labels: Iterable[float],
    role_frame: pd.DataFrame,
    split_indices: Iterable[int],
    *,
    threshold: float | None = None,
    alerts: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Any-active-anomaly versus stable-clean comparison, excluding recovery.

    The threshold remains the pre-existing threshold chosen by the caller. This
    function measures ranking/operating performance on a stable-control subset;
    it does not perform calibration or use test labels for selection.
    """
    score_arr = np.asarray(list(scores), dtype=float)
    label_arr = np.asarray(list(labels), dtype=float)
    alert_arr = None if alerts is None else np.asarray(list(alerts), dtype=float)
    roles = role_frame["temporal_role"].astype(str).to_numpy()
    if len(score_arr) != len(label_arr) or len(score_arr) != len(roles):
        raise ValueError("scores, labels, and temporal roles must have equal full-window length")
    if alert_arr is not None and len(alert_arr) != len(score_arr):
        raise ValueError("alerts must align with full-window scores")
    idx = np.asarray(list(split_indices), dtype=int)
    if len(idx) and (idx.min() < 0 or idx.max() >= len(score_arr)):
        raise ValueError("split indices are outside score bounds")

    positives = idx[(label_arr[idx] == 1) & (roles[idx] == ROLE_ACTIVE)]
    negatives = idx[(label_arr[idx] == 0) & (roles[idx] == ROLE_STABLE_CLEAN)]
    selected = np.concatenate([positives, negatives])
    selected = selected[np.isfinite(score_arr[selected]) & np.isfinite(label_arr[selected])]
    positive_set = set(positives.tolist())
    y = np.asarray([1 if int(i) in positive_set else 0 for i in selected], dtype=int)
    if alert_arr is None:
        metrics = evaluate_scores(score_arr[selected], y, threshold=threshold)
    else:
        metrics = evaluate_alerts(alert_arr[selected], y, score_arr[selected])
    idx_set = set(idx.tolist())
    metrics.update({
        "n_isolated_active_positive_windows": int(sum(1 for i in positives if np.isfinite(score_arr[i]))),
        "n_stable_clean_negative_windows": int(sum(1 for i in negatives if np.isfinite(score_arr[i]))),
        "n_recovery_only_excluded": int(sum(1 for i in idx_set if roles[i] == ROLE_RECOVERY_ONLY)),
        "n_active_recovery_overlap_excluded": int(sum(1 for i in idx_set if roles[i] == ROLE_ACTIVE_DURING_RECOVERY)),
        "positive_definition": "active anomaly windows with no prior recovery overlap",
        "negative_definition": "stable-clean windows outside any injection recovery support",
        "threshold_selection_performed": False,
    })
    return metrics

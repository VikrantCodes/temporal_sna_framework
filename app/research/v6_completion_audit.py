"""Reusable, conservative audits for the Temporal SNA v6 completion workflow.

These checks validate artifact integrity and descriptive performance. They never
convert synthetic injection labels into native social-abuse labels, or score
proxies into independently calibrated impact probabilities.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable

import numpy as np
import pandas as pd

EXPECTED_INJECTION_FAMILIES = (
    "NODE_ACTIVITY_BURST", "EDGE_BURST", "COORDINATED_GROUP",
    "TEMPORAL_DRIFT", "STAR_PATTERN", "BRIDGE_NODE", "CASCADE_SHAPE",
    "SOCKPUPPET_CLUSTER", "COMMUNITY_PERTURBATION", "NETWORK_STRUCTURAL_CHANGE",
)


def _first(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and not (isinstance(value, float) and math.isnan(value)) and str(value).strip() != "":
            return value
    return None


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer, float, np.floating)) and math.isfinite(float(value)):
        return bool(value)
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "passed", "pass", "success", "successful"}:
        return True
    if value in {"0", "false", "no", "n", "failed", "fail", "failure"}:
        return False
    return None


def _finite_float(value: Any) -> float | None:
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError, OverflowError):
        return None


def audit_injection_records(
    records: Iterable[dict[str, Any]],
    *,
    labels_by_window: dict[int, int] | None = None,
    volume_tolerance: float = 0.05,
    expected_families: Iterable[str] = EXPECTED_INJECTION_FAMILIES,
) -> dict[str, Any]:
    """Audit IDs, target windows, success flags, volume ratios, and target labels.

    The volume check follows this project's ratio convention:
    ``abs(final_events - baseline_events) / max(baseline_events, 1)``.
    It only declares a pass/fail for records explicitly marked preserve_volume.
    """
    rows = [dict(r) for r in records if isinstance(r, dict)]
    expected = set(map(str, expected_families))
    seen_ids: Counter[str] = Counter()
    families: Counter[str] = Counter()
    issues: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        iid = _first(row, "injection_id", "injectionId", "id")
        fam = str(_first(row, "anomaly_type", "family", "injection_family", "type") or "UNKNOWN").upper()
        target_raw = _first(row, "target_window", "target_window_id", "start_window", "anomaly_start_window", "window_id")
        try:
            target = int(target_raw) if target_raw is not None else None
        except (TypeError, ValueError):
            target = None
        success = _as_bool(_first(row, "injection_success", "success", "applied", "injected"))
        preserve = _as_bool(_first(row, "preserve_volume", "volume_preserving", "volume_preservation_requested"))
        ratio = _finite_float(_first(row, "volume_change_ratio", "volume_delta_ratio", "event_volume_change_ratio"))
        vp_flag = _as_bool(_first(row, "volume_preservation_success", "volume_preserved", "vp_success"))
        reasons: list[str] = []
        if iid is None:
            reasons.append("missing_injection_id")
        else:
            seen_ids[str(iid)] += 1
        if fam == "UNKNOWN":
            reasons.append("missing_family")
        else:
            families[fam] += 1
            if fam not in expected:
                reasons.append("family_not_in_expected_inventory")
        if target is None:
            reasons.append("missing_or_invalid_target_window")
        if success is False:
            reasons.append("injection_explicitly_failed")
        if preserve is True:
            if ratio is None:
                reasons.append("volume_preserving_requested_but_ratio_missing")
            else:
                calculated = ratio <= float(volume_tolerance)
                if vp_flag is None:
                    reasons.append("volume_preservation_success_flag_missing")
                elif vp_flag != calculated:
                    reasons.append("volume_flag_disagrees_with_ratio")
                if not calculated:
                    reasons.append("volume_preservation_ratio_out_of_tolerance")
        label_status = "not_checked_no_labels_supplied"
        if labels_by_window is not None and target is not None:
            if target not in labels_by_window:
                label_status = "target_window_missing_from_label_table"
                reasons.append("target_window_missing_from_label_table")
            elif int(labels_by_window[target]) != 1:
                label_status = "target_window_not_positive_in_supplied_labels"
                reasons.append("target_window_not_positive_in_supplied_labels")
            else:
                label_status = "target_window_positive_in_supplied_labels"
        details.append({
            "row_index": index, "injection_id": str(iid) if iid is not None else None,
            "family": fam, "target_window": target, "success_flag": success,
            "preserve_volume_requested": preserve, "volume_change_ratio": ratio,
            "volume_preservation_success_flag": vp_flag, "target_label_status": label_status,
            "audit_pass": not reasons, "issues": ";".join(reasons),
        })
    duplicates = sorted(iid for iid, count in seen_ids.items() if count > 1)
    for iid in duplicates:
        issues.append({"kind": "duplicate_injection_id", "injection_id": iid, "count": seen_ids[iid]})
    for rec in details:
        if not rec["audit_pass"]:
            issues.append({"kind": "record_integrity", **rec})
    missing_families = sorted(expected - set(families))
    result = {
        "schema_version": "v6_injection_integrity_audit_v1",
        "status": "complete_with_issues" if issues or missing_families else "complete",
        "scientific_claim": "injection record integrity only; not evidence of detector effectiveness",
        "records_seen": len(rows), "unique_injection_ids": len(seen_ids),
        "duplicate_injection_ids": duplicates,
        "expected_families": sorted(expected), "families_present": sorted(families),
        "family_record_counts": dict(sorted(families.items())),
        "families_not_seen_in_this_run": missing_families,
        "volume_tolerance": float(volume_tolerance),
        "record_pass_count": int(sum(bool(r["audit_pass"]) for r in details)),
        "record_issue_count": int(sum(not bool(r["audit_pass"]) for r in details)),
        "issues": issues, "details": details,
        "native_label_semantics": "target labels are checked only if explicitly provided; synthetic injection labels are not native temporal anomaly labels",
    }
    if not rows:
        result["status"] = "blocked_no_injection_records"
    return result


def prediction_error_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate per-model/seed/split detector confusion metrics and subgroup rows."""
    required = {"model", "label", "alert"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction table missing required columns: {sorted(missing)}")
    df = frame.copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df["alert"] = pd.to_numeric(df["alert"], errors="coerce")
    df = df[df["label"].isin([0, 1]) & df["alert"].isin([0, 1])].copy()
    group_cols = [x for x in ("model", "seed", "split", "temporal_role", "family") if x in df.columns]
    if "split" not in group_cols:
        group_cols.append("split")
        df["split"] = "unspecified"
    rows = []
    for keys, group in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        y, p = group["label"].astype(int), group["alert"].astype(int)
        tp = int(((y == 1) & (p == 1)).sum())
        fn = int(((y == 1) & (p == 0)).sum())
        fp = int(((y == 0) & (p == 1)).sum())
        tn = int(((y == 0) & (p == 0)).sum())
        row.update({
            "n_labeled": int(len(group)), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "fpr": fp / (fp + tn) if fp + tn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
            "alert_rate": float(p.mean()) if len(p) else None,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_seed_metrics(
    frame: pd.DataFrame,
    *,
    group_columns: Iterable[str] = ("model", "metric", "condition"),
    seed_column: str = "seed",
    value_column: str = "value",
) -> pd.DataFrame:
    """Report across-seed mean/SD without treating windows as independent seeds."""
    required = set(group_columns) | {seed_column, value_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Seed metric table missing columns: {sorted(missing)}")
    df = frame.copy()
    df[value_column] = pd.to_numeric(df[value_column], errors="coerce")
    df = df[np.isfinite(df[value_column])]
    rows = []
    for key, group in df.groupby(list(group_columns), dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        vals_by_seed = group.groupby(seed_column, dropna=False)[value_column].mean()
        vals = vals_by_seed.to_numpy(dtype=float)
        row = dict(zip(group_columns, key))
        row.update({
            "n_seeds": int(len(vals)), "mean": float(np.mean(vals)) if len(vals) else None,
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else None),
            "min_seed_metric": float(np.min(vals)) if len(vals) else None,
            "max_seed_metric": float(np.max(vals)) if len(vals) else None,
            "uncertainty_note": "SD is across independently seeded runs; it is not the within-run window SD",
        })
        rows.append(row)
    return pd.DataFrame(rows)


def paired_condition_differences(
    frame: pd.DataFrame,
    *,
    pair_columns: Iterable[str],
    condition_column: str,
    value_column: str,
    control_condition: str,
    comparison_condition: str,
) -> pd.DataFrame:
    """Match by seed/scenario/model before comparing volume conditions."""
    keys = list(pair_columns)
    required = set(keys) | {condition_column, value_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Paired condition table missing columns: {sorted(missing)}")
    df = frame.copy()
    df[value_column] = pd.to_numeric(df[value_column], errors="coerce")
    df = df[df[condition_column].isin([control_condition, comparison_condition])]
    duplicated = df.duplicated(keys + [condition_column], keep=False)
    if duplicated.any():
        raise ValueError("Paired comparison has duplicate rows per pair/condition; aggregate explicitly first")
    wide = df.pivot(index=keys, columns=condition_column, values=value_column).reset_index()
    for c in (control_condition, comparison_condition):
        if c not in wide.columns:
            wide[c] = np.nan
    wide["paired_difference_comparison_minus_control"] = wide[comparison_condition] - wide[control_condition]
    wide["pair_complete"] = wide[control_condition].notna() & wide[comparison_condition].notna()
    return wide


def counterfactual_dual_accounting(
    rows: Iterable[dict[str, Any]], *, minimum_score: float = 0.05,
) -> dict[str, Any]:
    """Recompute raw acceptance and conservative strict counterfactual acceptance."""
    records = [dict(r) for r in rows]
    raw_n = evaluated_n = strict_n = 0
    detail = []
    for index, row in enumerate(records):
        raw = _as_bool(_first(row, "accepted", "raw_accepted", "cf_raw_accepted")) is True
        evaluated = _as_bool(_first(row, "cf_evaluated", "counterfactual_evaluated", "counterfactual_checked")) is True
        action = str(_first(row, "action", "proposed_action", "selected_action") or "").upper()
        before = _finite_float(_first(row, "baseline_score", "before_score", "base_score"))
        after = _finite_float(_first(row, "counterfactual_score", "after_score", "cf_score"))
        mitigation_score = _finite_float(_first(row, "mitigation_score", "cf_mitigation_score", "acceptance_score"))
        strict_reasons = []
        if not raw: strict_reasons.append("not_raw_accepted")
        if not evaluated: strict_reasons.append("counterfactual_not_evaluated")
        if not action or action == "NO_ACTION": strict_reasons.append("no_intervention_action")
        if before is None or after is None: strict_reasons.append("finite_before_after_scores_required")
        elif not before > after: strict_reasons.append("counterfactual_score_not_reduced")
        if mitigation_score is None or mitigation_score < float(minimum_score): strict_reasons.append("mitigation_score_below_threshold_or_missing")
        strict = not strict_reasons
        raw_n += int(raw); evaluated_n += int(evaluated); strict_n += int(strict)
        detail.append({"row_index": index, "window_id": _first(row, "window_id", "window"), "policy": _first(row, "policy", "approach"), "raw_accepted": raw, "counterfactual_evaluated": evaluated, "strict_verified_accept": strict, "strict_reasons": ";".join(strict_reasons)})
    total = len(records)
    return {
        "status": "complete" if total else "blocked_no_rows", "n_decisions": total,
        "raw_accepted_count": raw_n, "counterfactual_evaluated_count": evaluated_n,
        "strict_verified_accept_count": strict_n,
        "raw_accept_rate": raw_n / total if total else None,
        "strict_verified_accept_rate_all_decisions": strict_n / total if total else None,
        "strict_verified_accept_rate_evaluated_only": strict_n / evaluated_n if evaluated_n else None,
        "accepted_without_counterfactual_count": sum(1 for x in detail if x["raw_accepted"] and not x["counterfactual_evaluated"]),
        "acceptance_threshold": float(minimum_score), "detail": detail,
        "interpretation": "separate estimands; strict graph-copy score acceptance is not evidence of observed real-world harm reduction",
    }


def calibration_proxy(
    labels: Iterable[Any], scores: Iterable[Any], *, n_bins: int = 10,
    independent_labels: bool = False, label_source: str | None = None,
) -> dict[str, Any]:
    """ECE/Brier report, explicitly blocked as independent calibration absent provenance."""
    y = np.asarray(list(labels), dtype=float)
    p = np.asarray(list(scores), dtype=float)
    if y.shape != p.shape:
        raise ValueError("labels and scores must have the same shape")
    keep = np.isfinite(y) & np.isfinite(p) & np.isin(y, [0, 1]) & (p >= 0) & (p <= 1)
    y, p = y[keep], p[keep]
    provenance_ok = bool(independent_labels and str(label_source or "").strip())
    if not len(y):
        return {"status": "blocked_no_valid_probability_rows", "n": 0, "brier": None, "ece": None, "independent_calibration_claim_allowed": False}
    edges = np.linspace(0, 1, int(max(2, n_bins)) + 1)
    ece = 0.0
    bins = []
    for i in range(len(edges) - 1):
        mask = (p >= edges[i]) & ((p <= edges[i + 1]) if i == len(edges)-2 else (p < edges[i+1]))
        if not mask.any(): continue
        confidence = float(np.mean(p[mask])); rate = float(np.mean(y[mask]))
        ece += float(mask.sum() / len(y)) * abs(confidence - rate)
        bins.append({"lower": float(edges[i]), "upper": float(edges[i+1]), "n": int(mask.sum()), "mean_score": confidence, "observed_positive_rate": rate})
    return {
        "status": "independent_label_proxy_review_required" if provenance_ok else "descriptive_synthetic_proxy_only",
        "n": int(len(y)), "brier": float(np.mean((p-y)**2)), "ece": float(ece), "bins": bins,
        "independent_calibration_claim_allowed": provenance_ok,
        "label_source": str(label_source) if label_source else None,
        "warning": "ECE/Brier on synthetic injection labels are descriptive anomaly-label agreement, not impact-risk probability calibration",
    }

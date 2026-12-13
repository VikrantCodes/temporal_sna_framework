"""Artifact-level diagnostics for the one-command v6 development workflow.

This module deliberately distinguishes implementation, execution evidence, and
scientific validation. Missing artifacts are blocked; they are never converted
into zero-valued results or implicit passes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

EXPECTED_INJECTION_FAMILIES = (
    "NODE_ACTIVITY_BURST", "EDGE_BURST", "COORDINATED_GROUP", "TEMPORAL_DRIFT",
    "STAR_PATTERN", "BRIDGE_NODE", "CASCADE_SHAPE", "SOCKPUPPET_CLUSTER",
    "COMMUNITY_PERTURBATION", "NETWORK_STRUCTURAL_CHANGE",
)
PREDICTION_FILENAMES = ("model_window_predictions.csv", "predictions.csv")
INJECTION_FILENAMES = ("injections.json", "injections.csv")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_baseline(project_root: str | Path, expected_count: int = 61) -> dict[str, Any]:
    root = Path(project_root).resolve()
    manifest_path = root / "experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json"
    if not manifest_path.is_file():
        return {"status": "blocked_missing_manifest", "manifest": str(manifest_path), "expected_hashes": expected_count, "verified_hashes": 0, "mismatches": []}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        hashes = payload.get("hashes_sha256", {})
        if not isinstance(hashes, dict) or len(hashes) != expected_count:
            return {"status": "blocked_unexpected_manifest_shape", "manifest": str(manifest_path), "expected_hashes": expected_count, "observed_hashes": len(hashes) if isinstance(hashes, dict) else None, "verified_hashes": 0, "mismatches": []}
    except Exception as exc:
        return {"status": "blocked_unreadable_manifest", "manifest": str(manifest_path), "error": f"{type(exc).__name__}: {exc}", "expected_hashes": expected_count, "verified_hashes": 0, "mismatches": []}
    mismatches = []
    verified = 0
    for rel, expected in hashes.items():
        path = root / str(rel).replace("\\", "/")
        actual = sha256_file(path) if path.is_file() else None
        if actual is not None:
            verified += 1
        if actual != str(expected).lower():
            mismatches.append({"path": str(rel), "expected": str(expected), "actual": actual})
    return {"status": "passed" if not mismatches else "failed", "manifest": str(manifest_path), "expected_hashes": len(hashes), "verified_hashes": verified, "mismatches": mismatches, "freeze_label": payload.get("freeze_label"), "run_id": payload.get("run_id")}


def _load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path).to_dict(orient="records")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        for key in ("injections", "records", "items", "data"):
            if isinstance(payload.get(key), list):
                return [row for row in payload[key] if isinstance(row, dict)]
    return []


def _value(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        value = row.get(name)
        if value is None:
            continue
        if isinstance(value, float) and math.isnan(value):
            continue
        if str(value).strip() != "":
            return value
    return None


def _boolean(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return bool(value)
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "pass", "passed", "success", "successful"}:
        return True
    if value in {"0", "false", "no", "n", "fail", "failed", "failure"}:
        return False
    return None


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def audit_injections(root: str | Path, *, volume_tolerance: float = 0.05, expected_preserve_volume: bool | None = None) -> dict[str, Any]:
    """Check injection artifacts and separate family presence from valid application."""
    base = Path(root).resolve()
    sources = sorted({p for name in INJECTION_FILENAMES for p in base.rglob(name) if p.is_file()})
    family_counts: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    run_rows = []
    detail_rows = []
    global_issues = []
    for path in sources:
        try:
            records = _load_records(path)
        except Exception as exc:
            run_rows.append({"artifact": str(path), "status": "unreadable", "error": f"{type(exc).__name__}: {exc}", "records": 0, "families": []})
            global_issues.append({"artifact": str(path), "issue": "unreadable_artifact"})
            continue
        local_ids: Counter[str] = Counter()
        families = set()
        local_issues = 0
        for idx, row in enumerate(records):
            fam = str(_value(row, "anomaly_type", "family", "injection_family", "type") or "UNKNOWN").upper()
            iid = _value(row, "injection_id", "injectionId", "id")
            target = _value(row, "target_window", "target_window_id", "start_window", "anomaly_start_window", "window_id")
            success = _boolean(_value(row, "injection_success", "success", "applied", "injected"))
            preserve = _boolean(_value(row, "preserve_volume", "volume_preserving", "volume_preservation_requested"))
            ratio = _finite(_value(row, "volume_change_ratio", "volume_delta_ratio", "event_volume_change_ratio"))
            ratio_flag = _boolean(_value(row, "volume_preservation_success", "volume_preserved", "vp_success"))
            issues = []
            if expected_preserve_volume is not None:
                if preserve is None:
                    issues.append("preserve_volume_flag_missing_for_condition_audit")
                elif preserve != bool(expected_preserve_volume):
                    issues.append("preserve_volume_flag_disagrees_with_condition")
            if iid is None:
                issues.append("missing_injection_id")
            else:
                local_ids[str(iid)] += 1
            if target is None:
                issues.append("missing_or_invalid_target_window")
            if fam not in set(EXPECTED_INJECTION_FAMILIES):
                issues.append("unknown_or_unexpected_family")
            else:
                family_counts[fam] += 1
                families.add(fam)
            if success is None:
                issues.append("injection_success_flag_missing")
            elif success is False:
                issues.append("injection_failed")
            should_audit_volume = preserve is True or expected_preserve_volume is True
            if should_audit_volume:
                if ratio is None:
                    issues.append("preserve_requested_but_volume_ratio_missing")
                else:
                    ratio_pass = abs(ratio) <= volume_tolerance
                    if ratio_flag is None:
                        issues.append("volume_success_flag_missing")
                    elif ratio_flag != ratio_pass:
                        issues.append("volume_success_flag_disagrees_with_ratio")
                    if not ratio_pass:
                        issues.append("volume_ratio_exceeds_tolerance")
            if issues:
                local_issues += 1
            detail_rows.append({"source_artifact": str(path), "row_index": idx, "injection_id": str(iid) if iid is not None else None, "family": fam, "target_window": target, "injection_success": success, "preserve_volume_requested": preserve, "expected_preserve_volume": expected_preserve_volume, "volume_change_ratio": ratio, "volume_preservation_success": ratio_flag, "audit_pass": not issues, "issues": ";".join(issues)})
        duplicates = sorted(iid for iid, n in local_ids.items() if n > 1)
        if duplicates:
            global_issues.append({"artifact": str(path), "issue": "duplicate_injection_ids_within_artifact", "ids": duplicates})
        status = "complete" if records and not local_issues and not duplicates else ("complete_with_issues" if records else "blocked_empty_injection_artifact")
        statuses[status] += 1
        run_rows.append({"artifact": str(path), "status": status, "records": len(records), "families": sorted(families), "missing_families_in_this_run": sorted(set(EXPECTED_INJECTION_FAMILIES) - families), "record_issues": local_issues, "duplicate_injection_ids": duplicates})
    present = sorted(f for f, n in family_counts.items() if n)
    missing = sorted(set(EXPECTED_INJECTION_FAMILIES) - set(present))
    preserve_rows = [r for r in detail_rows if r["preserve_volume_requested"] is True or r.get("expected_preserve_volume") is True]
    preserve_valid = [r for r in preserve_rows if r["volume_change_ratio"] is not None]
    out = {
        "schema_version": "v6_development_injection_audit_v3",
        "expected_preserve_volume_condition": expected_preserve_volume,
        "status": "blocked_no_injection_artifacts" if not sources else ("complete_with_issues" if global_issues or any(not r["audit_pass"] for r in detail_rows) or missing else "complete"),
        "artifact_count": len(sources), "records_seen": len(detail_rows),
        "expected_families": list(EXPECTED_INJECTION_FAMILIES), "families_observed": present, "families_missing": missing,
        "family_record_counts": dict(sorted(family_counts.items())), "run_artifacts": run_rows,
        "record_issue_count": sum(not bool(r["audit_pass"]) for r in detail_rows), "global_issues": global_issues,
        "volume_preservation": {"records_marked_preserving": len(preserve_rows), "records_with_numeric_ratio": len(preserve_valid), "ratio_missing_count": sum(r["volume_change_ratio"] is None for r in preserve_rows), "ratio_over_tolerance_count": sum(r["volume_change_ratio"] is not None and abs(r["volume_change_ratio"]) > volume_tolerance for r in preserve_rows), "success_flag_missing_count": sum(r["volume_preservation_success"] is None for r in preserve_rows), "flag_disagreement_count": sum(r["volume_change_ratio"] is not None and r["volume_preservation_success"] is not None and (r["volume_preservation_success"] != (abs(r["volume_change_ratio"]) <= volume_tolerance)) for r in preserve_rows), "tolerance": volume_tolerance, "status": "measured" if preserve_rows and len(preserve_valid) == len(preserve_rows) else ("blocked_missing_per_record_ratios" if preserve_rows else "not_applicable_no_preserve_records")},
        "scientific_claim": "record integrity and execution coverage only; synthetic injection labels are not native social anomaly labels and do not establish detector effectiveness",
    }
    return out, pd.DataFrame(detail_rows)


def find_prediction_files(root: str | Path) -> list[Path]:
    base = Path(root)
    preferred = sorted(p for p in base.rglob("model_window_predictions.csv") if p.is_file())
    # Use predictions.csv only when the preferred canonical exports are absent,
    # avoiding counting two representations of the same run twice.
    return preferred or sorted(p for p in base.rglob("predictions.csv") if p.is_file())


def collect_predictions(condition_roots: dict[str, str | Path]) -> tuple[pd.DataFrame, dict[str, Any]]:
    frames = []
    audit = {"artifacts": [], "missing_conditions": []}
    for condition, root in condition_roots.items():
        files = find_prediction_files(root)
        if not files:
            audit["missing_conditions"].append(condition)
        for path in files:
            try:
                frame = pd.read_csv(path)
            except Exception as exc:
                audit["artifacts"].append({"path": str(path), "condition": condition, "status": "unreadable", "error": f"{type(exc).__name__}: {exc}"})
                continue
            m = re.search(r"seed[_-](\d+)", str(path))
            if "seed" not in frame.columns and m:
                frame["seed"] = int(m.group(1))
            if "condition" not in frame.columns:
                frame["condition"] = condition
            if "source_artifact" not in frame.columns:
                frame["source_artifact"] = str(path)
            frames.append(frame)
            audit["artifacts"].append({"path": str(path), "condition": condition, "status": "loaded", "rows": len(frame), "seed_column_present": "seed" in frame.columns})
    return (pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()), audit


def detector_diagnostics(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return confusion table, long-form condition metrics, and family recall table."""
    if predictions.empty:
        empty = pd.DataFrame()
        return empty, empty, empty
    from app.research.v6_completion_audit import prediction_error_table
    tables = []
    for condition, frame in predictions.groupby("condition", dropna=False):
        required = {"model", "label", "alert"}
        if not required.issubset(frame.columns):
            continue
        try:
            report = prediction_error_table(frame)
            if not report.empty:
                report["condition"] = str(condition)
                tables.append(report)
        except Exception:
            continue
    metrics = pd.concat(tables, ignore_index=True, sort=False) if tables else pd.DataFrame()
    long_rows = []
    if not metrics.empty:
        id_cols = [c for c in ("condition", "model", "seed", "split", "temporal_role", "family") if c in metrics.columns]
        for _, row in metrics.iterrows():
            ident = {c: row.get(c) for c in id_cols}
            for metric in ("fpr", "recall", "precision", "alert_rate", "specificity"):
                if metric in metrics.columns:
                    value = _finite(row.get(metric))
                    if value is not None:
                        long_rows.append({**ident, "metric": metric, "value": value})
    long_df = pd.DataFrame(long_rows)
    family_rows = []
    if "label" in predictions.columns and "alert" in predictions.columns:
        df = predictions.copy()
        df["label_num"] = pd.to_numeric(df["label"], errors="coerce")
        df["alert_num"] = pd.to_numeric(df["alert"], errors="coerce")
        # Family recall is computed only from positive rows with a source-provided family field.
        for _, row in df[df["label_num"].eq(1) & df["alert_num"].isin([0, 1])].iterrows():
            raw = _value(row.to_dict(), "anomaly_types", "active_anomaly_family", "family", "anomaly_type")
            fams = [x.strip().upper() for x in re.split(r"[;,|]", str(raw)) if x.strip()] if raw is not None else ["UNKNOWN"]
            for fam in fams:
                family_rows.append({"condition": row.get("condition"), "model": row.get("model"), "seed": row.get("seed"), "split": row.get("split"), "family": fam, "label": int(row["label_num"]), "alert": int(row["alert_num"])})
    family_df = pd.DataFrame(family_rows)
    if not family_df.empty:
        keys = [c for c in ("condition", "model", "seed", "split", "family") if c in family_df.columns]
        grouped = []
        for key, group in family_df.groupby(keys, dropna=False):
            vals = key if isinstance(key, tuple) else (key,)
            item = dict(zip(keys, vals))
            tp = int(((group.label == 1) & (group.alert == 1)).sum())
            fn = int(((group.label == 1) & (group.alert == 0)).sum())
            item.update({"positive_labeled_rows": len(group), "tp": tp, "fn": fn, "recall": tp / (tp + fn) if tp + fn else None, "label_semantics": "source-provided benchmark labels; not native social-abuse ground truth"})
            grouped.append(item)
        family_df = pd.DataFrame(grouped)
    return metrics, long_df, family_df


def paired_volume_differences(metrics_long: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if metrics_long.empty or "condition" not in metrics_long:
        return pd.DataFrame(), {"status": "blocked_missing_condition_metrics", "matched_pairs": 0}
    required_pair_fields = [c for c in ("model", "seed", "split", "temporal_role", "family", "metric") if c in metrics_long.columns]
    needed = {"condition", "metric", "value", "model", "seed"}
    if not needed.issubset(metrics_long.columns):
        return pd.DataFrame(), {"status": "blocked_missing_pair_columns", "missing": sorted(needed - set(metrics_long.columns)), "matched_pairs": 0}
    df = metrics_long.copy()
    # A mean per model/seed/split/role/family/metric is computed first to remove duplicate row ambiguity.
    grouped = df.groupby(["condition"] + required_pair_fields, dropna=False, as_index=False)["value"].mean()
    if grouped.duplicated(required_pair_fields + ["condition"]).any():
        return pd.DataFrame(), {"status": "blocked_duplicate_pair_keys", "matched_pairs": 0}
    wide = grouped.pivot(index=required_pair_fields, columns="condition", values="value").reset_index()
    if "volume_changing" not in wide.columns or "volume_preserved" not in wide.columns:
        return wide, {"status": "blocked_missing_one_volume_condition", "matched_pairs": 0, "available_conditions": [c for c in wide.columns if c not in required_pair_fields]}
    wide["difference_preserved_minus_changing"] = wide["volume_preserved"] - wide["volume_changing"]
    wide["pair_complete"] = wide["volume_preserved"].notna() & wide["volume_changing"].notna()
    complete = wide[wide["pair_complete"]]
    summary = {
        "status": "complete_descriptive" if len(complete) else "blocked_no_complete_pairs",
        "matched_pairs": int(len(complete)), "unmatched_pair_keys": int(len(wide) - len(complete)),
        "mean_difference_preserved_minus_changing": float(complete["difference_preserved_minus_changing"].mean()) if len(complete) else None,
        "sd_difference": float(complete["difference_preserved_minus_changing"].std(ddof=1)) if len(complete) > 1 else (0.0 if len(complete) == 1 else None),
        "interpretation": "descriptive paired difference on synthetic benchmark label metrics; requires matched seeds/scenarios and does not imply volume preservation passed or intervention effectiveness",
    }
    return wide, summary


def paired_risk_proxy(predictions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if predictions.empty or not {"condition", "seed", "window_id"}.issubset(predictions.columns):
        return pd.DataFrame(), {"status": "blocked_missing_predictions_or_pair_keys", "matched_windows": 0}
    risk_col = next((c for c in ("traditional_rule_based_risk_score", "risk_score", "traditional_risk_score") if c in predictions.columns), None)
    if not risk_col:
        return pd.DataFrame(), {"status": "blocked_missing_risk_proxy_column", "matched_windows": 0}
    df = predictions.copy()
    df["risk_num"] = pd.to_numeric(df[risk_col], errors="coerce")
    keys = [c for c in ("seed", "window_id") if c in df.columns]
    # A model-window prediction file repeats the same rule-derived risk proxy
    # once per detector/model. Collapse those rows to one seed/window/condition
    # value so model availability cannot silently reweight the proxy.
    scores = df.groupby(keys + ["condition"], dropna=False, as_index=False).agg(
        risk_num=("risk_num", "mean"),
        n_model_rows=("risk_num", "count"),
        n_distinct_proxy_values=("risk_num", "nunique"),
    )
    if scores.duplicated(keys + ["condition"]).any():
        return pd.DataFrame(), {"status": "blocked_ambiguous_pair_keys", "matched_windows": 0, "risk_column": risk_col}
    wide = scores.pivot(index=keys, columns="condition", values="risk_num").reset_index()
    if not {"volume_changing", "volume_preserved"}.issubset(wide.columns):
        return wide, {"status": "blocked_missing_one_volume_condition", "matched_windows": 0, "risk_column": risk_col}
    wide["risk_delta_preserved_minus_changing"] = wide["volume_preserved"] - wide["volume_changing"]
    complete = wide[np.isfinite(wide["volume_changing"]) & np.isfinite(wide["volume_preserved"])]
    return wide, {"status": "descriptive_paired_risk_proxy" if len(complete) else "blocked_no_finite_pairs", "matched_windows": int(len(complete)), "risk_column": risk_col, "mean_delta": float(complete["risk_delta_preserved_minus_changing"].mean()) if len(complete) else None, "independent_risk_impact_labels_available": False, "n_pairs_with_duplicate_model_rows": int(((scores.groupby(keys + ["condition"], dropna=False)["n_model_rows"].sum()) > 1).sum()), "note": "risk score collapsed to one value per seed/window/condition; proxy remains rule-derived and is not independent impact-risk ground truth"}


def summarize_counterfactual_artifacts(root: str | Path, *, minimum_score: float = 0.05) -> tuple[dict[str, Any], pd.DataFrame]:
    from app.research.v6_completion_audit import counterfactual_dual_accounting
    base = Path(root)
    # Prefer the paired comparison table when present. It already includes the
    # agent-selected and fixed-control decisions for the same sampled windows;
    # also loading agentic_decisions.csv would double-count those decisions.
    files = sorted(p for p in base.rglob("mitigation_comparison.csv") if p.is_file())
    if not files:
        files = sorted(p for p in base.rglob("agentic_decisions.csv") if p.is_file())
    all_details = []
    per_artifact = []
    raw_total = evaluated_total = strict_total = decision_total = 0
    for path in files:
        try:
            frame = pd.read_csv(path)
            records = frame.to_dict(orient="records")
            summary = counterfactual_dual_accounting(records, minimum_score=minimum_score)
            raw_total += int(summary.get("raw_accepted_count", 0))
            evaluated_total += int(summary.get("counterfactual_evaluated_count", 0))
            strict_total += int(summary.get("strict_verified_accept_count", 0))
            decision_total += int(summary.get("n_decisions", 0))
            for row in summary.get("detail", []):
                all_details.append({"source_artifact": str(path), **row})
            per_artifact.append({"source_artifact": str(path), "status": summary.get("status"), "n_decisions": summary.get("n_decisions"), "raw_accepted_count": summary.get("raw_accepted_count"), "counterfactual_evaluated_count": summary.get("counterfactual_evaluated_count"), "strict_verified_accept_count": summary.get("strict_verified_accept_count")})
        except Exception as exc:
            per_artifact.append({"source_artifact": str(path), "status": "unreadable", "error": f"{type(exc).__name__}: {exc}"})
    summary = {
        "status": "complete_descriptive" if decision_total else "blocked_no_counterfactual_artifact_rows",
        "source_artifact_count": len(files), "n_decisions": decision_total,
        "raw_accepted_count": raw_total, "counterfactual_evaluated_count": evaluated_total,
        "strict_verified_accept_count": strict_total,
        "raw_accept_rate": raw_total / decision_total if decision_total else None,
        "strict_accept_rate_all_decisions": strict_total / decision_total if decision_total else None,
        "strict_accept_rate_evaluated_only": strict_total / evaluated_total if evaluated_total else None,
        "accepted_without_counterfactual_count": max(0, raw_total - evaluated_total),
        "per_artifact": per_artifact,
        "interpretation": "raw and strict counts are different estimands; strict graph-copy score acceptance is not observed real-world harm reduction",
    }
    return summary, pd.DataFrame(all_details)


def workflow_readiness(*, injection: dict, detector_rows: int, cf: dict, twin: dict | None, lmstudio: dict | None, agentic_summary: dict | None, parity: dict | None, cross_dataset: dict | None, browser_manual: str = "manual_checklist_required") -> dict[str, Any]:
    observed = set(injection.get("families_observed", []))
    missing = sorted(set(EXPECTED_INJECTION_FAMILIES) - observed)
    twin_status = (twin or {}).get("status", "not_run")
    lm_status = (lmstudio or {}).get("status", "not_run")
    return {
        "schema_version": "v6_remaining_workflow_readiness_v1",
        "overall_status": "development_evidence_collected_review_required",
        "anomaly_families": {"implemented_inventory": len(EXPECTED_INJECTION_FAMILIES), "observed_in_run_artifacts": len(observed), "missing_from_artifacts": missing, "complete_execution_coverage": not missing},
        "detector_diagnostics": {"status": "complete_descriptive" if detector_rows else "blocked_missing_prediction_artifacts", "metric_rows": int(detector_rows), "thresholds_retuned": False},
        "counterfactual_accounting": {"status": cf.get("status", "blocked"), "raw_accepted_count": cf.get("raw_accepted_count"), "strict_verified_accept_count": cf.get("strict_verified_accept_count")},
        "ai_twin": {"development_skill_status": twin_status, "confirmatory_gate_pass": bool((twin or {}).get("confirmatory_gate_pass", False)), "native_anomaly_labels_available": False, "causal_intervention_effects_validated": False},
        "lm_studio": {"runtime_status": lm_status, "agentic_pilot_status": (agentic_summary or {}).get("status", "not_run")},
        "representation_parity": {"status": (parity or {}).get("status", "not_run"), "interpretation": "only a same-input, same-window parity artifact can support parity"},
        "cross_dataset_generalization": {"status": (cross_dataset or {}).get("status", "blocked_awaiting_source_run"), "label_semantics": "synthetic benchmark labels only unless independently documented otherwise"},
        "browser_manual_acceptance": browser_manual,
        "independent_risk_impact_labels": "BLOCKED_NO_INDEPENDENT_LABELS",
        "native_temporal_social_anomaly_labels": "BLOCKED_NO_NATIVE_LABELS",
        "observed_mitigation_effects": "BLOCKED_SIMULATION_ONLY",
        "confirmatory_holdout": "NOT_RUN_BY_DESIGN_FREEZE_PROTOCOL_FIRST",
        "scientific_claim": "development workflow and artifact diagnostics only; not a claim of real-world social abuse detection or causal mitigation effectiveness",
    }

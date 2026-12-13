"""Signature-compatible Twin bridge with training-scaled CI recovery.

The bridge repairs legacy Twin reports that have forecast detail CSVs but do not
emit a bootstrap skill CI. Any recovered interval is computed from saved held-out
predictions and training-only state scaling; missing artifacts never become a pass.
"""
from __future__ import annotations

import functools
import inspect
import json
import math
from pathlib import Path
from typing import Any


def _num(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def classify_skill_gate(ci_payload: dict | None, *, min_windows: int = 3) -> dict:
    ci = ci_payload if isinstance(ci_payload, dict) else {}
    low = _num(ci.get("ci_low", ci.get("lower", ci.get("ci_lower"))))
    high = _num(ci.get("ci_high", ci.get("upper", ci.get("ci_upper"))))
    skill = _num(ci.get("skill", ci.get("observed_skill", ci.get("skill_vs_persistence"))))
    try:
        n = int(ci.get("n_windows", ci.get("n_test_windows", 0)) or 0)
    except (TypeError, ValueError, OverflowError):
        n = 0
    if n < min_windows or low is None or high is None or low > high or skill is None:
        status = "INCONCLUSIVE_HELDOUT_SKILL"
        reason = "CI/point skill missing or invalid, or too few finite held-out windows"
    elif low > 0.0 and skill > 0.0:
        status = "PASS_HELDOUT_SKILL_WITH_CI"
        reason = "95% moving-block-bootstrap CI lower bound and point RMSE skill are above zero versus persistence"
    elif high <= 0.0:
        status = "FAIL_HELDOUT_SKILL_WITH_CI"
        reason = "95% moving-block-bootstrap CI upper bound is at or below zero versus persistence"
    else:
        status = "INCONCLUSIVE_HELDOUT_SKILL"
        reason = "95% moving-block-bootstrap CI overlaps zero versus persistence"
    return {
        "status": status,
        "skill_vs_persistence": skill,
        "ci95_low": low,
        "ci95_high": high,
        "n_windows": n,
        "criterion": "PASS only when the entire 95% moving-block-bootstrap CI and point estimate for training-scaled RMSE skill versus persistence are above zero",
        "reason": reason,
    }


_KWARG_ALIASES = {
    "bootstrap_samples": ("n_bootstrap", "bootstrap_replicates", "bootstrap_iterations", "n_bootstrap_samples"),
    "confirmatory_unseen_holdout": ("confirmatory_holdout", "unseen_holdout_attested"),
}


def _compatible_kwargs(original, args: tuple, kwargs: dict) -> tuple[dict, dict]:
    signature = inspect.signature(original)
    params = signature.parameters
    accepts_arbitrary = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    positional_names = [name for name, p in params.items() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    assigned_positionally = set(positional_names[:len(args)])
    forwarded, unsupported, translated, duplicate = {}, {}, {}, {}
    for key, value in kwargs.items():
        if key in assigned_positionally:
            duplicate[key] = value
        elif accepts_arbitrary or key in params:
            forwarded[key] = value
        else:
            alias = next((candidate for candidate in _KWARG_ALIASES.get(key, ()) if candidate in params), None)
            if alias and alias not in assigned_positionally:
                forwarded[alias] = value
                translated[key] = alias
            else:
                unsupported[key] = value
    return forwarded, {
        "original_signature": str(signature), "requested_kwargs": dict(kwargs),
        "forwarded_kwargs": dict(forwarded), "translated_kwargs": translated,
        "unsupported_kwargs": unsupported, "duplicate_positional_kwargs_ignored": duplicate,
        "compatibility_warning": bool(unsupported or duplicate),
    }


def _blocked_ci(reason: str, **extra) -> dict:
    return {
        "status": "blocked_missing_or_invalid_artifacts", "n_windows": 0,
        "skill": None, "ci_low": None, "ci_high": None,
        "skill_definition": "pooled RMSE skill across training-standardized target metrics; scales fitted only on train partition",
        "recovery_status": "blocked", "recovery_reason": reason, **extra,
    }


def compute_twin_skill_ci_from_artifacts(
    output_dir: str | Path,
    report: dict | None = None,
    *, n_bootstrap: int = 2000, block_length: int | None = None, seed: int = 42,
) -> dict:
    """Compute paired moving-block CI from persisted held-out predictions.

    Training means/scales come exclusively from the chronological training section
    of topology_state_windows.csv, never from held-out targets. Per-window rows are
    retained only when the observed/predicted/baseline values are finite for every
    metric included in the aggregate.
    """
    import numpy as np
    import pandas as pd
    from app.research.integrated_quality import moving_block_bootstrap_skill

    root = Path(output_dir)
    report = report if isinstance(report, dict) else {}
    file_map = report.get("files") if isinstance(report.get("files"), dict) else {}
    detail_name = file_map.get("forecast_detail") or "topology_forecast_detail.csv"
    state_name = file_map.get("state_windows") or "topology_state_windows.csv"
    detail_path = root / str(detail_name)
    state_path = root / str(state_name)
    if not detail_path.is_file():
        return _blocked_ci(f"forecast detail file missing: {detail_path}", source_detail=str(detail_path), source_state=str(state_path))
    if not state_path.is_file():
        return _blocked_ci(f"training state table missing for leakage-free scaling: {state_path}", source_detail=str(detail_path), source_state=str(state_path))

    try:
        detail = pd.read_csv(detail_path)
        states = pd.read_csv(state_path)
    except Exception as exc:
        return _blocked_ci(f"could not read Twin artifacts: {type(exc).__name__}: {exc}", source_detail=str(detail_path), source_state=str(state_path))

    def find_col(frame, choices):
        return next((name for name in choices if name in frame.columns), None)

    win_col = find_col(detail, ("window_index", "target_window_index", "window_id"))
    metric_col = find_col(detail, ("metric", "metric_name", "target_metric"))
    obs_col = find_col(detail, ("observed", "actual", "target"))
    pred_col = find_col(detail, ("predicted", "prediction", "model_prediction"))
    base_col = find_col(detail, ("persistence_prediction", "baseline_prediction", "persistence", "baseline"))
    state_win_col = find_col(states, ("window_index", "window_id"))
    required = {"window": win_col, "metric": metric_col, "observed": obs_col, "predicted": pred_col, "persistence": base_col}
    missing = [k for k, v in required.items() if v is None]
    if missing or state_win_col is None:
        return _blocked_ci("required columns missing: " + ", ".join(missing + (["state window index"] if state_win_col is None else [])), source_detail=str(detail_path), source_state=str(state_path), columns=list(detail.columns), state_columns=list(states.columns))
    if detail.empty:
        return _blocked_ci("forecast detail table is empty", source_detail=str(detail_path), source_state=str(state_path))

    d = detail[[win_col, metric_col, obs_col, pred_col, base_col]].copy()
    d[win_col] = pd.to_numeric(d[win_col], errors="coerce")
    d[metric_col] = d[metric_col].astype(str)
    for col in (obs_col, pred_col, base_col):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d[np.isfinite(d[win_col].to_numpy(dtype=float))]
    if d.empty:
        return _blocked_ci("no numeric held-out window indices in detail table", source_detail=str(detail_path), source_state=str(state_path))
    d[win_col] = d[win_col].astype(int)
    duplicated = d.duplicated([win_col, metric_col], keep=False)
    if duplicated.any():
        return _blocked_ci("duplicate (window, metric) prediction rows; refusing implicit averaging", duplicate_rows=int(duplicated.sum()), source_detail=str(detail_path))

    metric_order = list(dict.fromkeys(d[metric_col].tolist()))
    state = states.copy()
    state[state_win_col] = pd.to_numeric(state[state_win_col], errors="coerce")
    state = state[np.isfinite(state[state_win_col].to_numpy(dtype=float))].copy()
    if state.empty:
        return _blocked_ci("no numeric window index in state table", source_state=str(state_path))
    state[state_win_col] = state[state_win_col].astype(int)

    n_total = _num(report.get("n_windows"))
    if n_total is None:
        n_total = float(state[state_win_col].nunique())
    splits = report.get("chronological_splits") if isinstance(report.get("chronological_splits"), dict) else {}
    train_range = splits.get("train_windows")
    if isinstance(train_range, (list, tuple)) and len(train_range) == 2 and _num(train_range[1]) is not None:
        train_end_exclusive = int(train_range[1]) + 1
    else:
        train_end_exclusive = int(math.floor(float(n_total) * 0.60))
    try:
        lookback = max(1, int(report.get("lookback_windows", 4)))
    except (TypeError, ValueError):
        lookback = 4
    train_mask = (state[state_win_col] >= lookback) & (state[state_win_col] < train_end_exclusive)
    train = state.loc[train_mask]
    if len(train) < 8:
        return _blocked_ci("fewer than eight chronological target rows available for train-only metric scaling", train_target_rows=int(len(train)), train_end_exclusive=train_end_exclusive, lookback=lookback, source_state=str(state_path))

    # Use only metrics available in both the training state table and held-out detail.
    usable_metrics, means, scales, excluded_metrics = [], {}, {}, {}
    for metric in metric_order:
        if metric not in state.columns:
            excluded_metrics[metric] = "not present in state window table"
            continue
        vals = pd.to_numeric(train[metric], errors="coerce").to_numpy(dtype=float)
        if len(vals) == 0 or not np.isfinite(vals).all():
            excluded_metrics[metric] = "training metric has missing/non-finite values"
            continue
        mean = float(np.mean(vals))
        scale = float(np.std(vals, ddof=0))
        if not math.isfinite(mean) or not math.isfinite(scale):
            excluded_metrics[metric] = "training mean/scale non-finite"
            continue
        usable_metrics.append(metric)
        means[metric] = mean
        scales[metric] = scale if scale > 1e-12 else 1.0
    if not usable_metrics:
        return _blocked_ci("no shared target metrics can be scaled from finite train-only rows", excluded_metrics=excluded_metrics, source_detail=str(detail_path), source_state=str(state_path))

    def make_matrix(value_col):
        pivot = d.pivot(index=win_col, columns=metric_col, values=value_col).reindex(columns=usable_metrics)
        return pivot.to_numpy(dtype=float), pivot.index.to_numpy(dtype=int)

    obs_m, windows = make_matrix(obs_col)
    pred_m, pred_windows = make_matrix(pred_col)
    base_m, base_windows = make_matrix(base_col)
    if not (np.array_equal(windows, pred_windows) and np.array_equal(windows, base_windows)):
        return _blocked_ci("held-out observed/predicted/persistence window indices do not align", source_detail=str(detail_path))
    complete = np.isfinite(obs_m).all(axis=1) & np.isfinite(pred_m).all(axis=1) & np.isfinite(base_m).all(axis=1)
    excluded_windows = int((~complete).sum())
    if complete.sum() < 3:
        return _blocked_ci("fewer than three complete finite held-out windows remain after paired row validation", candidate_windows=int(len(windows)), finite_complete_windows=int(complete.sum()), excluded_incomplete_windows=excluded_windows, source_detail=str(detail_path))
    obs_m, pred_m, base_m = obs_m[complete], pred_m[complete], base_m[complete]
    complete_windows = windows[complete]
    mean_vec = np.asarray([means[m] for m in usable_metrics], dtype=float)
    scale_vec = np.asarray([scales[m] for m in usable_metrics], dtype=float)
    # The same train-only scaling defines the aggregate model-selection metric.
    obs_z = (obs_m - mean_vec) / scale_vec
    pred_z = (pred_m - mean_vec) / scale_vec
    base_z = (base_m - mean_vec) / scale_vec
    ci = moving_block_bootstrap_skill(obs_z, pred_z, base_z, n_bootstrap=max(100, int(n_bootstrap)), block_length=block_length, seed=int(seed))
    ci.update({
        "recovery_status": "recomputed_from_saved_heldout_predictions",
        "source_detail": str(detail_path), "source_state": str(state_path),
        "skill_definition": "pooled RMSE skill across training-standardized target metrics; per-metric mean and population SD fitted only on chronological training target rows",
        "scale_fit_partition": {"start_window_index_inclusive": lookback, "end_window_index_exclusive": train_end_exclusive, "n_target_rows": int(len(train))},
        "target_metrics_used": usable_metrics,
        "target_metrics_excluded": excluded_metrics,
        "candidate_test_windows": int(len(windows)),
        "n_windows": int(len(complete_windows)),
        "excluded_incomplete_windows": excluded_windows,
        "n_bootstrap_requested": int(n_bootstrap),
        "block_length_requested": block_length,
        "bootstrap_seed": int(seed),
        "heldout_window_index_min": int(complete_windows.min()),
        "heldout_window_index_max": int(complete_windows.max()),
    })
    return ci


def _artifacts_are_present(output_dir: Path, report: dict) -> bool:
    file_map = report.get("files") if isinstance(report.get("files"), dict) else {}
    detail = output_dir / str(file_map.get("forecast_detail") or "topology_forecast_detail.csv")
    states = output_dir / str(file_map.get("state_windows") or "topology_state_windows.csv")
    return detail.is_file() and states.is_file()


def wrap_run_topology_digital_twin(original):
    if getattr(original, "_v132_wrapped", False) or getattr(original, "_v131_wrapped", False) or getattr(original, "_v13_wrapped", False):
        return original

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        forwarded, compatibility = _compatible_kwargs(original, args, kwargs)
        signature = inspect.signature(original)
        bound = signature.bind_partial(*args, **forwarded)
        output_dir = bound.arguments.get("output_dir")
        if output_dir is None:
            output_dir = kwargs.get("output_dir") or (args[1] if len(args) >= 2 else None)
        report = original(*args, **forwarded)
        if not isinstance(report, dict):
            return report

        out = Path(output_dir) if output_dir is not None else None
        fs = report.get("forecast_selection") if isinstance(report.get("forecast_selection"), dict) else {}
        ci = fs.get("moving_block_bootstrap_skill_ci")
        requested_bootstrap = kwargs.get("bootstrap_samples", kwargs.get("n_bootstrap", 2000))
        try:
            requested_bootstrap = max(100, int(requested_bootstrap))
        except (TypeError, ValueError):
            requested_bootstrap = 2000
        requested_seed = kwargs.get("bootstrap_seed", kwargs.get("seed", 42))
        try:
            requested_seed = int(requested_seed)
        except (TypeError, ValueError):
            requested_seed = 42
        requested_block = kwargs.get("bootstrap_block_length", kwargs.get("block_length"))
        try:
            requested_block = None if requested_block is None else max(1, int(requested_block))
        except (TypeError, ValueError):
            requested_block = None

        # Always prefer scale-correct reconstruction when both persisted artifacts
        # are present. Legacy core functions may emit no CI or an unscaled CI.
        if out is not None and _artifacts_are_present(out, report):
            ci = compute_twin_skill_ci_from_artifacts(out, report, n_bootstrap=requested_bootstrap, block_length=requested_block, seed=requested_seed)
            if not isinstance(report.get("forecast_selection"), dict):
                report["forecast_selection"] = {"selection_partition": "unknown_legacy_report"}
            report["forecast_selection"]["moving_block_bootstrap_skill_ci"] = ci
            if ci.get("skill") is not None:
                report["forecast_selection"]["test_skill_vs_persistence"] = ci["skill"]
        elif not isinstance(ci, dict):
            ci = _blocked_ci("CI missing and saved forecast/state artifacts unavailable for leakage-free reconstruction")

        # Unsupported CLI flags are not silently described as applied. The CI above
        # is independently recomputed from artifacts using the requested resamples.
        compatibility["bootstrap_requested_samples"] = requested_bootstrap
        compatibility["bootstrap_effective_setting"] = "recomputed_from_saved_predictions" if out is not None and _artifacts_are_present(out, report) else "unverified_or_unavailable"
        compatibility["bootstrap_finite_resamples_reported"] = ci.get("n_bootstrap") if isinstance(ci, dict) else None
        compatibility["warnings"] = []
        if "bootstrap_samples" in compatibility.get("unsupported_kwargs", {}):
            compatibility["warnings"].append("Underlying Twin function did not accept bootstrap_samples; interval was recomputed from saved predictions using requested resample count." if compatibility["bootstrap_effective_setting"] == "recomputed_from_saved_predictions" else "Underlying Twin function did not accept bootstrap_samples and artifact-based recomputation was unavailable.")
        if "confirmatory_unseen_holdout" in compatibility.get("unsupported_kwargs", {}):
            compatibility["warnings"].append("Underlying Twin function did not accept confirmatory holdout attestation; confirmatory_gate_pass forced false.")

        gate = classify_skill_gate(ci)
        attested = bool(ci.get("confirmatory_unseen_holdout_attested", False)) if isinstance(ci, dict) else False
        if "confirmatory_unseen_holdout" in compatibility.get("unsupported_kwargs", {}):
            attested = False
        gate["confirmatory_unseen_holdout_attested"] = attested
        gate["confirmatory_gate_pass"] = bool(attested and gate["status"] == "PASS_HELDOUT_SKILL_WITH_CI")
        gate["confirmatory_interpretation"] = "Operator attestation is not independently verifiable; development split skill does not establish confirmatory validity."
        gate["native_anomaly_labels_available"] = bool(report.get("native_anomaly_labels_available", False))
        gate["causal_intervention_effects_validated"] = bool(report.get("causal_intervention_effects_validated", False))

        report["held_out_skill_gate"] = {**(ci if isinstance(ci, dict) else {}), **gate}
        report["skill_gate_status"] = gate["status"]
        report["confirmatory_gate_pass"] = gate["confirmatory_gate_pass"]
        report["confirmatory_gate_is_operator_attested_not_verified"] = True
        report["twin_claim_scope"] = "window-level structural metric forecasting and graph-copy what-if only; not a production twin, native anomaly detector, or causal effect estimate"
        report["runtime_compatibility"] = compatibility
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / "topology_twin_gate.json").write_text(json.dumps(gate | {"runtime_compatibility": compatibility}, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
            (out / "topology_twin_report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return report
    wrapped._v132_wrapped = True
    return wrapped

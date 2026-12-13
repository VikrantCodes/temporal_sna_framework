"""Offline sensitivity study for the research-only collective decision policy.

Important protocol properties:
* Policy decisions are computed from CollectiveState only; labels are joined
  afterward for evaluation and never affect a decision or which counterfactuals
  are selected.
* The sweep compares score/agreement/risk thresholds, risk gate semantics,
  and gate order on identical windows.
* Counterfactuals use one fixed action per window on a graph copy. An accepted
  score/cost counterfactual is not treated as proof that the window is an
  anomaly or that a real network would improve.
* This module never selects a threshold automatically and never executes an
  action. Tune on validation/development runs, then evaluate the chosen policy
  unchanged on untouched test runs.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from app.agent.action_schema import VALID_ACTION_TYPES
from app.research.action_selection import ActionCandidate
from app.research.decision_policy import DecisionPolicy, DEFER, MITIGATE, NO_ACTION
from app.research.state import CollectiveState


DEFAULT_SENSITIVITY_GRID: dict[str, list[Any]] = {
    "action_score_threshold": [0.60, 0.65, 0.70, 0.75, 0.80],
    "no_action_score_threshold": [0.20, 0.30, 0.40],
    "min_decision_agreement": [0.50, 0.67, 0.80],
    "min_risk_score": [0.25, 0.35, 0.45],
    "risk_gate_mode": ["level_and_score", "score_only", "level_only"],
    "risk_gate_order": ["score_first", "risk_first"],
}
DEFAULT_CF_ACTION = {"action": "EDGE_DOWNWEIGHTING", "parameters": {"factor": 0.5}}
METRIC_COLUMNS = (
    # Sample composition and action counts make it possible to audit what each
    # policy was evaluated on instead of reporting rates without denominators.
    "n_windows",
    "n_labeled",
    "n_anomalous",
    "n_clean",
    "n_policy_gate_pass",
    "n_no_action",
    "n_defer",
    # Keep class-conditional abstention rates in the across-seed aggregate.
    # Total defer_rate alone can hide a policy that defers nearly every anomaly.
    "anomaly_defer_rate",
    "clean_defer_rate",
    "gate_pass_precision",
    "gate_pass_recall",
    "false_positive_gate_pass_rate",
    "missed_anomaly_no_action_rate",
    "defer_rate",
    "decision_coverage",
    "selective_accuracy",
    "counterfactual_gate_pass_n",
    "counterfactual_evaluated_n",
    "counterfactual_coverage",
    "counterfactual_accepted_rate",
    "counterfactual_mean_reduction_ratio",
    "counterfactual_negative_reduction_rate",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _policy_id(config: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(_canonical_json(dict(config)).encode("utf-8")).hexdigest()[:12]
    return f"policy_{digest}"


def make_policy_grid(
    grid: Mapping[str, Sequence[Any]] | None = None,
    *,
    base_policy: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return deterministic valid grid configurations; no label data is accepted."""
    merged_grid = {k: list(v) for k, v in DEFAULT_SENSITIVITY_GRID.items()}
    if grid:
        unknown = set(grid) - set(merged_grid)
        if unknown:
            raise ValueError(f"unknown sensitivity grid dimensions: {sorted(unknown)}")
        for key, values in grid.items():
            if not values:
                raise ValueError(f"sensitivity grid dimension {key!r} cannot be empty")
            merged_grid[key] = list(values)
    base = dict(base_policy or {})
    # Defaults not swept stay fixed and are explicitly represented in each policy.
    defaults = {
        "min_available_detectors": 2,
        "min_comparable_scores": 2,
        "actionable_risk_levels": ["medium", "high", "critical"],
    }
    defaults.update(base)
    fields = list(DEFAULT_SENSITIVITY_GRID)
    policies: list[dict[str, Any]] = []
    seen: set[str] = set()
    for values in itertools.product(*(merged_grid[k] for k in fields)):
        cfg = {**defaults, **dict(zip(fields, values))}
        cfg["actionable_risk_levels"] = list(cfg["actionable_risk_levels"])
        if not 0 <= float(cfg["no_action_score_threshold"]) < float(cfg["action_score_threshold"]) <= 1:
            continue
        policy_id = _policy_id({k: cfg[k] for k in sorted(cfg)})
        if policy_id in seen:
            continue
        # Validate config using the same policy implementation used at runtime.
        DecisionPolicy(cfg)
        seen.add(policy_id)
        policies.append({"policy_id": policy_id, **cfg})
    if not policies:
        raise ValueError("sensitivity grid produced no valid policy configurations")
    return policies


def _to_state(value: CollectiveState | Mapping[str, Any]) -> CollectiveState:
    """Hydrate JSON state records when the module is used outside the live run."""
    if isinstance(value, CollectiveState):
        return value
    # Reusing a complete generic deserializer here would duplicate the schema's
    # validation. Offline fixed-policy evaluation operates directly on the raw
    # observable evidence fields through _observation_from_record instead.
    raise TypeError("sweep_policy_states expects CollectiveState objects")


def _state_observables(state: CollectiveState) -> dict[str, Any]:
    fused = state.fused_evidence
    if fused is None:
        # Runtime states are fused before entering this module. Keep incomplete
        # states evaluable as DEFER rather than inventing evidence.
        available_count = sum(1 for e in state.detector_evidence if e.available)
        comparable_count = sum(1 for e in state.detector_evidence if e.available and e.score_comparable)
        agreement_count = sum(1 for e in state.detector_evidence if e.available and e.decision is not None)
        score = None
        agreement = None
    else:
        available_count = int(fused.available_detector_count)
        comparable_count = int(fused.score_detector_count)
        agreement_count = int(fused.decision_detector_count)
        score = fused.comparable_score_mean
        agreement = fused.decision_agreement
    try:
        risk_score = float(state.risk_state.get("risk_score"))
        if not math.isfinite(risk_score):
            risk_score = None
    except (TypeError, ValueError):
        risk_score = None
    risk_level = state.risk_state.get("risk_level")
    return {
        "window_id": int(state.window_id),
        "available_detector_count": available_count,
        "score_detector_count": comparable_count,
        "decision_detector_count": agreement_count,
        "score": score,
        "agreement": agreement,
        "risk_score": risk_score,
        "risk_level": str(risk_level).lower() if risk_level is not None else None,
    }


def _counterfactual_panel(
    states_by_id: Mapping[int, CollectiveState],
    proposed_window_ids: Iterable[int],
    *,
    verifier: Any | None,
    action_config: Mapping[str, Any] | None,
) -> dict[int, dict[str, Any]]:
    cfg = dict(DEFAULT_CF_ACTION)
    cfg["parameters"] = dict(DEFAULT_CF_ACTION["parameters"])
    if action_config:
        cfg.update(dict(action_config))
        cfg["parameters"] = dict(action_config.get("parameters", DEFAULT_CF_ACTION["parameters"]))
    action = str(cfg.get("action", ""))
    parameters = dict(cfg.get("parameters") or {})
    if action not in VALID_ACTION_TYPES or action == "NO_ACTION":
        raise ValueError(f"counterfactual action must be a supported intervention, got {action!r}")

    output: dict[int, dict[str, Any]] = {}
    for window_id in sorted(set(int(x) for x in proposed_window_ids)):
        base = {
            "window_id": window_id,
            "counterfactual_action": action,
            "counterfactual_parameters": parameters,
            "cf_evaluated": False,
            "accepted": None,
            "reduction_ratio": None,
            "reduction_pct": None,
            "mitigation_score": None,
            "intervention_cost": None,
            "graph_copy_only": True,
            "execution_performed": False,
            "ground_truth_used_for_acceptance": False,
            "interpretation": "counterfactual score/cost criterion only; not anomaly correctness or real-world benefit",
        }
        state = states_by_id.get(window_id)
        if state is None:
            base["cf_status"] = "state_missing"
            output[window_id] = base
            continue
        targets = state.mitigation_context.get("target_candidates", [])
        if not isinstance(targets, (list, tuple)) or not targets:
            base["cf_status"] = "no_grounded_targets"
            output[window_id] = base
            continue
        if verifier is None:
            base["cf_status"] = "verifier_not_configured"
            output[window_id] = base
            continue
        candidate = ActionCandidate(
            candidate_id=f"sensitivity:w{window_id}:{action}",
            action=action,
            targets=tuple(str(x) for x in targets),
            parameters=parameters,
            reason="fixed action for policy-sensitivity counterfactual comparison",
            estimated_cost=float(cfg["estimated_cost"]) if cfg.get("estimated_cost") is not None else None,
        )
        try:
            if hasattr(verifier, "verify_action"):
                verified = dict(verifier.verify_action(state, candidate))
            elif callable(verifier):
                verified = dict(verifier(state, candidate))
            else:
                raise TypeError("verifier must be callable or expose verify_action")
            evaluated = verified.get("cf_evaluated") is True
            base.update({
                "cf_status": "evaluated" if evaluated else "not_evaluated",
                "cf_evaluated": evaluated,
                "accepted": verified.get("accepted") if evaluated and isinstance(verified.get("accepted"), bool) else None,
                "reduction_ratio": verified.get("reduction_ratio") if evaluated else None,
                "reduction_pct": verified.get("reduction_pct") if evaluated else None,
                "mitigation_score": verified.get("mitigation_score") if evaluated else None,
                "intervention_cost": verified.get("intervention_cost") if evaluated else None,
                "acceptance_basis": verified.get("acceptance_basis", "existing_mitigation_engine_score_reduction_minus_cost"),
                "verified_action_name": verified.get("action", action),
            })
        except Exception as exc:  # Per-window errors are auditable and do not abort the sweep.
            base["cf_status"] = "verification_error"
            base["error"] = f"{type(exc).__name__}: {exc}"[:500]
        output[window_id] = base
    return output


def _metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"n": 0}
    def rate(num: int, den: int) -> float | None:
        return (float(num / den) if den else None)

    labels = pd.to_numeric(frame.get("label", pd.Series(dtype=float)), errors="coerce")
    labeled = frame[labels.isin([0, 1])].copy()
    if len(labeled):
        labeled["label"] = pd.to_numeric(labeled["label"], errors="coerce").astype(int)
    decisions = frame["policy_decision"].astype(str)
    positives = labeled[labeled["label"] == 1]
    negatives = labeled[labeled["label"] == 0]
    tp = int(((labeled["label"] == 1) & (labeled["policy_decision"] == MITIGATE)).sum()) if len(labeled) else 0
    fp = int(((labeled["label"] == 0) & (labeled["policy_decision"] == MITIGATE)).sum()) if len(labeled) else 0
    anomaly_no_action = int(((labeled["label"] == 1) & (labeled["policy_decision"] == NO_ACTION)).sum()) if len(labeled) else 0
    deferred_all = int((decisions == DEFER).sum())
    decided = labeled[labeled["policy_decision"].isin([MITIGATE, NO_ACTION])]
    correct_decided = int((
        ((decided["label"] == 1) & (decided["policy_decision"] == MITIGATE))
        | ((decided["label"] == 0) & (decided["policy_decision"] == NO_ACTION))
    ).sum()) if len(decided) else 0
    mitigate_rows = frame[frame["policy_decision"] == MITIGATE]
    if len(mitigate_rows) and "cf_evaluated" in mitigate_rows.columns:
        cf_evaluated = mitigate_rows[mitigate_rows["cf_evaluated"].map(lambda x: x is True or str(x).lower() == "true")]
    else:
        cf_evaluated = mitigate_rows.iloc[0:0]
    reduction = pd.to_numeric(cf_evaluated.get("reduction_ratio", pd.Series(dtype=float)), errors="coerce")
    accepted = cf_evaluated.get("cf_accepted", pd.Series(dtype=object))
    bool_accepts = accepted[accepted.map(lambda x: isinstance(x, bool))] if len(accepted) else accepted

    result: dict[str, Any] = {
        "n_windows": int(len(frame)),
        "n_labeled": int(len(labeled)),
        "n_anomalous": int(len(positives)),
        "n_clean": int(len(negatives)),
        "n_policy_gate_pass": int((decisions == MITIGATE).sum()),
        "n_no_action": int((decisions == NO_ACTION).sum()),
        "n_defer": deferred_all,
        "defer_rate": rate(deferred_all, len(frame)),
        "decision_coverage": rate(int((decisions != DEFER).sum()), len(frame)),
        "gate_pass_precision": rate(tp, tp + fp),
        "gate_pass_recall": rate(tp, len(positives)),
        "false_positive_gate_pass_rate": rate(fp, len(negatives)),
        "missed_anomaly_no_action_rate": rate(anomaly_no_action, len(positives)),
        "anomaly_defer_rate": rate(int((positives["policy_decision"] == DEFER).sum()), len(positives)),
        "clean_defer_rate": rate(int((negatives["policy_decision"] == DEFER).sum()), len(negatives)),
        "selective_accuracy": rate(correct_decided, len(decided)),
        "counterfactual_gate_pass_n": int(len(mitigate_rows)),
        "counterfactual_evaluated_n": int(len(cf_evaluated)),
        "counterfactual_coverage": rate(int(len(cf_evaluated)), int(len(mitigate_rows))),
        "counterfactual_accepted_rate": rate(int(bool_accepts.sum()), int(len(bool_accepts))) if len(bool_accepts) else None,
        "counterfactual_mean_reduction_ratio": float(reduction.mean()) if reduction.notna().any() else None,
        "counterfactual_negative_reduction_rate": rate(int((reduction < 0).sum()), int(reduction.notna().sum())) if reduction.notna().any() else None,
        "actions_executed": False,
        "counterfactual_is_not_correctness_evidence": True,
    }
    return result


def sweep_policy_states(
    states: Sequence[CollectiveState],
    *,
    labels_by_window: Mapping[int, int | None] | None = None,
    evaluation_by_window: Mapping[int, Mapping[str, Any]] | None = None,
    base_policy: Mapping[str, Any] | None = None,
    grid: Mapping[str, Sequence[Any]] | None = None,
    verifier: Any | None = None,
    counterfactual_action: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run threshold/order variants over the same states and one fixed CF action.

    Returns ``per_window_rows, summary_rows, counterfactual_panel``. Labels are
    not passed into DecisionPolicy or used to choose which windows receive CFs.
    """
    states = [_to_state(x) for x in states]
    if len({int(s.window_id) for s in states}) != len(states):
        raise ValueError("state window IDs must be unique for sensitivity analysis")
    variants = make_policy_grid(grid, base_policy=base_policy)
    obs_by_id = {int(s.window_id): _state_observables(s) for s in states}
    states_by_id = {int(s.window_id): s for s in states}

    # Compute every variant decision before accessing evaluation labels.
    staged: list[dict[str, Any]] = []
    windows_to_verify: set[int] = set()
    decisions_by_window: dict[int, set[str]] = {wid: set() for wid in states_by_id}
    for variant in variants:
        cfg = {k: v for k, v in variant.items() if k != "policy_id"}
        policy = DecisionPolicy(cfg)
        for state in states:
            decision = policy.decide(state)
            wid = int(state.window_id)
            decisions_by_window[wid].add(decision.decision)
            if decision.decision == MITIGATE:
                windows_to_verify.add(wid)
            staged.append({
                "policy_id": variant["policy_id"],
                **{k: variant[k] for k in DEFAULT_SENSITIVITY_GRID},
                "window_id": wid,
                "policy_decision": decision.decision,
                "policy_reason": decision.reason,
                "fused_score": decision.score,
                "decision_agreement": decision.decision_agreement,
                "risk_score": decision.risk_score,
                "risk_level": decision.risk_level,
                "available_detector_count": obs_by_id[wid]["available_detector_count"],
                "score_detector_count": obs_by_id[wid]["score_detector_count"],
                "decision_detector_count": obs_by_id[wid]["decision_detector_count"],
            })

    # A common fixed-action CF panel is computed for the union of all candidate
    # windows. This allows apples-to-apples CF metrics across policy variants.
    cf_panel_map = _counterfactual_panel(
        states_by_id, windows_to_verify, verifier=verifier, action_config=counterfactual_action
    )
    labels = {int(k): v for k, v in (labels_by_window or {}).items()}
    evals = {int(k): dict(v) for k, v in (evaluation_by_window or {}).items()}
    by_variant: dict[str, list[dict[str, Any]]] = {}
    per_window_rows: list[dict[str, Any]] = []
    for row in staged:
        wid = int(row["window_id"])
        cf = cf_panel_map.get(wid, {})
        # Only an actual policy proposal receives its CF result in its metrics.
        if row["policy_decision"] == MITIGATE:
            row.update({
                "counterfactual_action": cf.get("counterfactual_action"),
                "cf_status": cf.get("cf_status", "not_requested"),
                "cf_evaluated": bool(cf.get("cf_evaluated", False)),
                "cf_accepted": cf.get("accepted"),
                "reduction_ratio": cf.get("reduction_ratio"),
                "reduction_pct": cf.get("reduction_pct"),
                "mitigation_score": cf.get("mitigation_score"),
                "intervention_cost": cf.get("intervention_cost"),
                "cf_interpretation": cf.get("interpretation"),
                "execution_performed": False,
            })
        else:
            row.update({
                "counterfactual_action": None,
                "cf_status": "not_proposed_by_policy",
                "cf_evaluated": False,
                "cf_accepted": None,
                "reduction_ratio": None,
                "reduction_pct": None,
                "mitigation_score": None,
                "intervention_cost": None,
                "cf_interpretation": "No policy proposal; no counterfactual result attached.",
                "execution_performed": False,
            })
        # Join labels and annotation/fold metadata only after all policy decisions
        # have been computed and CF-selection windows are fixed.
        row["label"] = labels.get(wid)
        row.update(evals.get(wid, {}))
        per_window_rows.append(dict(row))
        by_variant.setdefault(str(row["policy_id"]), []).append(dict(row))

    summary_rows: list[dict[str, Any]] = []
    variant_by_id = {str(v["policy_id"]): v for v in variants}
    for policy_id, rows in by_variant.items():
        variant = variant_by_id[policy_id]
        summary_rows.append({
            "policy_id": policy_id,
            **{k: variant[k] for k in DEFAULT_SENSITIVITY_GRID},
            "min_available_detectors": int(variant["min_available_detectors"]),
            "min_comparable_scores": int(variant["min_comparable_scores"]),
            "actionable_risk_levels_json": _canonical_json(variant["actionable_risk_levels"]),
            **_metric_summary(rows),
        })
    summary_rows.sort(key=lambda r: tuple(float(r[k]) if isinstance(r[k], (int, float)) else str(r[k]) for k in DEFAULT_SENSITIVITY_GRID))
    panel = [cf_panel_map[wid] for wid in sorted(cf_panel_map)]
    return per_window_rows, summary_rows, panel


def load_state_records(path: str | Path) -> list[dict[str, Any]]:
    """Load states from JSONL for fixed-policy holdout evaluation."""
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid state JSONL at line {line_no}: {exc}") from exc
            if not isinstance(row, dict) or row.get("window_id") is None:
                raise ValueError(f"invalid state record at line {line_no}")
            rows.append(row)
    return rows


def policy_decision_from_record(record: Mapping[str, Any], policy_config: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the production DecisionPolicy implementation to a JSON state record."""
    from app.research.evidence import DetectorEvidence
    from app.research.evidence_fusion import EvidenceFusion, EvidenceFusionResult

    evidence = tuple(DetectorEvidence(**dict(e)) for e in record.get("detector_evidence", []))
    fused_payload = record.get("fused_evidence")
    fused = None
    if isinstance(fused_payload, Mapping):
        data = dict(fused_payload)
        data["comparable_model_names"] = tuple(data.get("comparable_model_names") or ())
        data["alerted_model_names"] = tuple(data.get("alerted_model_names") or ())
        fused = EvidenceFusionResult(**data)
    state = CollectiveState(
        window_id=int(record["window_id"]),
        timestamp=record.get("timestamp"),
        temporal_context=record.get("temporal_context", {}),
        graph_context=record.get("graph_context", {}),
        sna_context=record.get("sna_context", {}),
        detector_evidence=evidence,
        fused_evidence=fused,
        anomaly_characteristics=record.get("anomaly_characteristics", {}),
        risk_state=record.get("risk_state", {}),
        uncertainty_state=record.get("uncertainty_state", {}),
        history_state=record.get("history_state", {}),
        mitigation_context=record.get("mitigation_context", {}),
        metadata=record.get("metadata", {}),
    )
    # Use the saved (possibly weighted) fusion exactly. Old records lacking this
    # field are recomputed with default weights; labels are never consulted.
    if state.fused_evidence is None:
        state = state.with_fusion(EvidenceFusion().combine(state.detector_evidence, window_id=state.window_id))
    decision = DecisionPolicy(policy_config).decide(state)
    return decision.to_dict()


def evaluate_fixed_policy_records(
    state_records: Sequence[Mapping[str, Any]],
    labels_by_window: Mapping[int, int | None],
    policy_config: Mapping[str, Any],
    evaluation_by_window: Mapping[int, Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one preselected policy on held-out records, without a grid search."""
    rows = []
    evals = {int(k): dict(v) for k, v in (evaluation_by_window or {}).items()}
    labels = {int(k): v for k, v in labels_by_window.items()}
    for record in state_records:
        decision = policy_decision_from_record(record, policy_config)
        wid = int(record["window_id"])
        row = {
            "window_id": wid,
            "policy_decision": decision["decision"],
            "policy_reason": decision["reason"],
            "fused_score": decision["score"],
            "decision_agreement": decision["decision_agreement"],
            "risk_score": decision["risk_score"],
            "risk_level": decision["risk_level"],
            "label": labels.get(wid),
            "actions_executed": False,
        }
        row.update(evals.get(wid, {}))
        rows.append(row)
    summary = _metric_summary(rows)
    summary["policy_config"] = dict(policy_config)
    summary["evaluation_mode"] = "fixed_policy_heldout_no_sweep"
    summary["policy_thresholds_tuned_on_this_data"] = False
    return rows, summary


def aggregate_development_summaries(run_summary_paths: Sequence[str | Path], min_runs: int = 2) -> pd.DataFrame:
    """Aggregate per-run development sensitivity summaries across distinct runs."""
    if len(run_summary_paths) < int(min_runs):
        raise ValueError(f"need at least {min_runs} development runs; got {len(run_summary_paths)}")
    frames = []
    for path in run_summary_paths:
        p = Path(path)
        frame = pd.read_csv(p)
        if "policy_id" not in frame.columns:
            raise ValueError(f"sensitivity summary missing policy_id: {p}")
        fallback_run_id = p.parent.parent.parent.name
        if "run_id" in frame.columns and frame["run_id"].notna().any():
            frame["source_run"] = str(frame["run_id"].dropna().iloc[0])
        else:
            frame["source_run"] = fallback_run_id
        frames.append(frame)
    all_rows = pd.concat(frames, ignore_index=True)
    # Prevent accidentally treating duplicate paths/run output as independent seeds.
    source_runs = all_rows["source_run"].dropna().astype(str)
    if source_runs.nunique() < int(min_runs):
        raise ValueError(f"need at least {min_runs} distinct run folders; found {source_runs.nunique()}")
    key_cols = ["policy_id", *DEFAULT_SENSITIVITY_GRID.keys(), "min_available_detectors", "min_comparable_scores", "actionable_risk_levels_json"]
    numeric_metrics = [c for c in METRIC_COLUMNS if c in all_rows.columns]
    grouped = all_rows.groupby(key_cols, dropna=False, sort=True)
    agg = grouped[numeric_metrics].agg(["mean", "std", "count"]).reset_index()
    # Flatten pandas' multi-index columns into explicit across-run names.
    flat_columns = []
    for col in agg.columns:
        if isinstance(col, tuple):
            flat_columns.append("_".join(str(x) for x in col if x not in (None, "")))
        else:
            flat_columns.append(str(col))
    agg.columns = flat_columns
    run_counts = grouped["source_run"].nunique().rename("development_runs_n").reset_index()
    agg = agg.merge(run_counts, on=key_cols, how="left")
    return agg.sort_values(["gate_pass_precision_mean", "false_positive_gate_pass_rate_mean", "decision_coverage_mean"], ascending=[False, True, False], na_position="last")

#!/usr/bin/env python3
"""Recover gate-only policy sensitivity metrics from saved CollectiveState artifacts.

Use this when an earlier suite saved states and evaluation labels but was run before
sensitivity artifact output was wired. It deliberately does NOT fabricate or reuse
counterfactual results. This is an offline policy-gate sweep; counterfactual coverage
is zero/unavailable and must not be interpreted as failed mitigation performance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from app.research.decision_sensitivity import (
    DEFAULT_SENSITIVITY_GRID,
    _metric_summary,
    make_policy_grid,
    policy_decision_from_record,
    load_state_records,
)


def _jsonl_contains_labels(records: list[dict[str, Any]]) -> bool:
    return any(("label" in r or "family" in r) for r in records)


def _recover_run(run_dir: Path, out_root: Path, base_policy: dict[str, Any], grid: dict[str, Any] | None) -> dict[str, Any]:
    state_dir = run_dir / "collective_controller"
    states_path = state_dir / "collective_states.jsonl"
    decisions_path = state_dir / "collective_decisions.csv"
    summary_path = state_dir / "collective_summary.json"
    if not states_path.is_file() or not decisions_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"{run_dir}: requires collective_controller/collective_states.jsonl, collective_decisions.csv, and collective_summary.json")

    controller_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if str(controller_summary.get("sample_partition", "")).lower() != "validation":
        raise ValueError(f"{run_dir}: saved controller sample_partition is not 'validation'; refusing to tune on non-validation data")

    records = load_state_records(states_path)
    if not records:
        raise ValueError(f"{run_dir}: no saved collective states")
    if _jsonl_contains_labels(records):
        raise ValueError(f"{run_dir}: a state record contains label/family fields; refusing potential label leakage")
    wids = [int(r["window_id"]) for r in records]
    if len(wids) != len(set(wids)):
        raise ValueError(f"{run_dir}: duplicate window IDs in saved states")

    decisions = pd.read_csv(decisions_path)
    needed = {"window_id", "label", "sample_partition"}
    missing = sorted(needed - set(decisions.columns))
    if missing:
        raise ValueError(f"{run_dir}: decisions table is missing columns {missing}")
    partitions = set(decisions["sample_partition"].dropna().astype(str).str.lower())
    if partitions != {"validation"}:
        raise ValueError(f"{run_dir}: decisions table partitions are {sorted(partitions)}, not validation only")
    if decisions["window_id"].duplicated().any():
        raise ValueError(f"{run_dir}: duplicate window IDs in decisions table")
    decision_ids = set(pd.to_numeric(decisions["window_id"], errors="raise").astype(int))
    if decision_ids != set(wids):
        raise ValueError(f"{run_dir}: saved state window IDs and decision window IDs differ")

    decisions["window_id"] = pd.to_numeric(decisions["window_id"], errors="raise").astype(int)
    label_rows = decisions.set_index("window_id").to_dict(orient="index")
    labels: dict[int, int] = {}
    evaluation: dict[int, dict[str, Any]] = {}
    for wid, row in label_rows.items():
        value = pd.to_numeric(pd.Series([row.get("label")]), errors="coerce").iloc[0]
        if pd.isna(value) or float(value) not in (0.0, 1.0):
            continue
        labels[int(wid)] = int(value)
        evaluation[int(wid)] = {
            "family": row.get("family"),
            "sample_partition": "validation",
            "sample_role": row.get("sample_role", "recovered_saved_state"),
            "run_id": str(row.get("run_id", run_dir.name)),
        }
    if not labels:
        raise ValueError(f"{run_dir}: no binary ground-truth validation labels in decisions table")

    variants = make_policy_grid(grid, base_policy=base_policy)
    staged: list[dict[str, Any]] = []
    # Policy decisions are computed from state records first; labels join afterward.
    for variant in variants:
        config = {k: v for k, v in variant.items() if k != "policy_id"}
        for record in records:
            decision = policy_decision_from_record(record, config)
            wid = int(record["window_id"])
            staged.append({
                "policy_id": variant["policy_id"],
                **{k: variant[k] for k in DEFAULT_SENSITIVITY_GRID},
                "min_available_detectors": int(variant["min_available_detectors"]),
                "min_comparable_scores": int(variant["min_comparable_scores"]),
                "actionable_risk_levels_json": json.dumps(variant["actionable_risk_levels"], separators=(",", ":")),
                "window_id": wid,
                "policy_decision": decision["decision"],
                "policy_reason": decision.get("reason"),
                "fused_score": decision.get("score"),
                "decision_agreement": decision.get("decision_agreement"),
                "risk_score": decision.get("risk_score"),
                "risk_level": decision.get("risk_level"),
                "label": labels.get(wid),
                **evaluation.get(wid, {}),
                "cf_status": "not_available_in_original_run",
                "cf_evaluated": False,
                "cf_accepted": None,
                "reduction_ratio": None,
                "reduction_pct": None,
                "execution_performed": False,
                "recovery_mode": "gate_only_from_persisted_states",
            })

    rows_by_policy: dict[str, list[dict[str, Any]]] = {}
    for row in staged:
        rows_by_policy.setdefault(str(row["policy_id"]), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for variant in variants:
        pid = str(variant["policy_id"])
        metrics = _metric_summary(rows_by_policy[pid])
        summary_rows.append({
            "policy_id": pid,
            **{k: variant[k] for k in DEFAULT_SENSITIVITY_GRID},
            "min_available_detectors": int(variant["min_available_detectors"]),
            "min_comparable_scores": int(variant["min_comparable_scores"]),
            "actionable_risk_levels_json": json.dumps(variant["actionable_risk_levels"], separators=(",", ":")),
            **metrics,
            "run_id": run_dir.name,
            "sample_partition": "validation",
            "recovery_mode": "gate_only_from_persisted_states",
            "counterfactual_panel_available": False,
            "labels_used_for_policy_decisions": False,
            "actions_executed": False,
        })

    run_id = run_dir.name
    out_dir = out_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    per_window_path = out_dir / "decision_sensitivity_per_window.csv"
    summary_out_path = out_dir / "decision_sensitivity_summary.csv"
    pd.DataFrame(staged).to_csv(per_window_path, index=False)
    pd.DataFrame(summary_rows).to_csv(summary_out_path, index=False)
    meta = {
        "status": "complete_gate_only_recovery",
        "source_run": str(run_dir),
        "run_id": run_id,
        "sample_partition": "validation",
        "state_count": len(records),
        "labeled_validation_windows": len(labels),
        "policy_variant_count": len(variants),
        "recovery_mode": "gate_only_from_persisted_states",
        "counterfactual_panel_available": False,
        "counterfactual_metrics_warning": "The source run did not emit the sensitivity counterfactual panel. CF metrics are unavailable, not evidence of action failure. No counterfactuals were fabricated or rerun.",
        "labels_used_for_policy_decisions": False,
        "policy_decisions_replayed_from_saved_state": True,
    }
    (out_dir / "decision_sensitivity_recovery.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Recovered gate-only sensitivity for {run_id}: {len(records)} states, {len(variants)} policies")
    print(f"  summary: {summary_out_path}")
    print("  counterfactual results: unavailable in original run; not fabricated")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-suite", required=True, help="suite root containing saved per-run collective controller artifacts")
    parser.add_argument("--policy-overlay", required=True, help="validation sensitivity YAML overlay")
    parser.add_argument("--output-dir", required=True, help="new output directory for recovered, gate-only CSVs")
    args = parser.parse_args()

    suite = Path(args.development_suite)
    if not suite.is_dir():
        raise FileNotFoundError(suite)
    overlay_path = Path(args.policy_overlay)
    config = yaml.safe_load(overlay_path.read_text(encoding="utf-8")) or {}
    controller = config.get("collective_controller", config)
    base_policy = dict(controller.get("decision_policy", {}))
    sensitivity_cfg = dict(controller.get("decision_sensitivity", {}))
    if controller.get("sample_partition") != "validation":
        raise ValueError("policy overlay must explicitly use sample_partition: validation")
    if not sensitivity_cfg.get("enabled", False):
        raise ValueError("policy overlay must enable decision_sensitivity")
    grid = sensitivity_cfg.get("grid")

    state_files = sorted(suite.rglob("collective_states.jsonl"))
    state_files = [p for p in state_files if p.parent.name == "collective_controller"]
    if not state_files:
        raise FileNotFoundError(
            f"No saved collective_controller/collective_states.jsonl found under {suite}. "
            "This suite cannot be recovered offline; install the complete patch and rerun the development suite."
        )
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    recovered = []
    for states_path in state_files:
        run_dir = states_path.parent.parent
        recovered.append(_recover_run(run_dir, out_root, base_policy, grid))
    run_ids = {str(x["run_id"]) for x in recovered}
    print(f"Recovered {len(recovered)} run(s); distinct run IDs={len(run_ids)}")
    print("This recovery is gate-only. Do not report counterfactual performance from these files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

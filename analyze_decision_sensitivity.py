#!/usr/bin/env python3
"""Aggregate validation-only collective-policy sensitivity results and score a fixed held-out policy.

All I/O is local. This utility never calls LM Studio or any remote service.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

try:
    from app.research.decision_sensitivity import (
        aggregate_development_summaries,
        evaluate_fixed_policy_records,
        load_state_records,
    )
except ModuleNotFoundError as exc:
    if exc.name == "app.research.decision_sensitivity":
        raise SystemExit(
            "Missing app/research/decision_sensitivity.py. Extract the COMPLETE "
            "decision-policy sensitivity patch ZIP into the project root; copying only "
            "the root-level analyzer and YAML overlay is not sufficient."
        ) from exc
    raise

SENSITIVITY_RELATIVE = Path("collective_controller/decision_sensitivity/decision_sensitivity_summary.csv")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL {path} line {line_no}: {exc}") from exc
            if isinstance(item, dict):
                rows.append(item)
    return rows


def _find_summaries(roots: list[Path]) -> list[Path]:
    found: set[Path] = set()
    for root in roots:
        if root.is_file() and root.name == SENSITIVITY_RELATIVE.name:
            found.add(root.resolve())
            continue
        if not root.exists():
            raise FileNotFoundError(root)
        direct = root / SENSITIVITY_RELATIVE
        if direct.is_file():
            found.add(direct.resolve())
        else:
            found.update(p.resolve() for p in root.rglob(SENSITIVITY_RELATIVE.name))
    return sorted(found)


def aggregate(args: argparse.Namespace) -> int:
    roots = [Path(x) for x in args.development_runs]
    summaries = _find_summaries(roots)
    if not summaries:
        raise FileNotFoundError("no per-run decision_sensitivity_summary.csv files found under the supplied development paths")
    # Protect against accidentally tuning on the test split or aggregating a
    # wiring-only run with no labels.
    for summary_path in summaries:
        frame = pd.read_csv(summary_path)
        if "sample_partition" not in frame.columns or set(frame["sample_partition"].dropna().astype(str)) != {"validation"}:
            raise ValueError(f"development aggregation accepts validation-partition results only: {summary_path}")
        if "n_labeled" not in frame.columns or not (pd.to_numeric(frame["n_labeled"], errors="coerce").fillna(0) > 0).all():
            raise ValueError(f"sensitivity run has no labeled validation windows and is only a wiring smoke test: {summary_path}")
    # Do not silently mix a recovered gate-only sweep (no counterfactual panel)
    # with a full in-run sweep that evaluated a shared fixed-action counterfactual.
    recovery_flags: set[str] = set()
    for summary_path in summaries:
        frame = pd.read_csv(summary_path, nrows=5)
        if "recovery_mode" in frame.columns:
            recovery_flags.update(frame["recovery_mode"].dropna().astype(str).tolist())
        else:
            recovery_flags.add("full_sensitivity_with_counterfactual_panel")
    if len(recovery_flags) > 1:
        raise ValueError(
            "cannot aggregate a mixture of gate-only recovered summaries and full sensitivity summaries: "
            f"{sorted(recovery_flags)}. Keep these analyses separate."
        )
    recovery_mode = next(iter(recovery_flags), "full_sensitivity_with_counterfactual_panel")
    cf_panel_available = recovery_mode != "gate_only_from_persisted_states"
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    aggregated = aggregate_development_summaries(summaries, min_runs=args.min_runs)
    aggregated["sample_partition"] = "validation"
    aggregated["recovery_mode"] = recovery_mode
    aggregated["counterfactual_panel_available"] = cf_panel_available
    csv_path = outdir / "decision_sensitivity_development_aggregate.csv"
    aggregated.to_csv(csv_path, index=False)
    run_ids: set[str] = set()
    for summary_path in summaries:
        df = pd.read_csv(summary_path, nrows=1)
        if "run_id" in df.columns and len(df):
            run_ids.add(str(df.iloc[0]["run_id"]))
        else:
            run_ids.add(summary_path.parent.parent.parent.name)
    meta = {
        "status": "complete",
        "protocol": "collective_policy_sensitivity_aggregate_v1",
        "development_run_count": len(run_ids),
        "development_run_ids": sorted(run_ids),
        "sample_partition": "validation",
        "summary_files": [str(p) for p in summaries],
        "aggregate_csv": str(csv_path),
        "threshold_selection_automatic": False,
        "recovery_mode": recovery_mode,
        "counterfactual_panel_available": cf_panel_available,
        "policy_selection_warning": "Choose thresholds using development/validation runs only. The table contains trade-offs; it does not name a universally best policy.",
        "counterfactual_warning": (
            "Counterfactual acceptance is based on graph-copy score reduction minus configured cost; it is not proof of anomaly correctness or real-world network benefit."
            if cf_panel_available else
            "No counterfactual panel was available in the original runs. Counterfactual fields in this gate-only recovery are unavailable, not failed; do not report counterfactual performance from this aggregate."
        ),
    }
    json_path = outdir / "decision_sensitivity_development_aggregate.json"
    json_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Aggregated {len(run_ids)} development runs from {len(summaries)} per-run summaries")
    print(f"CSV: {csv_path}")
    print(f"Audit: {json_path}")
    print("No policy was automatically selected.")
    if not cf_panel_available:
        print("WARNING: this is a gate-only recovery; fixed-action counterfactual results are unavailable.")
    return 0


def export_policy(args: argparse.Namespace) -> int:
    source = Path(args.development_summary)
    if not source.is_file():
        raise FileNotFoundError(source)
    table = pd.read_csv(source)
    if "policy_id" not in table.columns:
        raise ValueError("development summary has no policy_id column")
    if "sample_partition" not in table.columns or set(table["sample_partition"].dropna().astype(str)) != {"validation"}:
        raise ValueError("export-policy requires a sensitivity summary explicitly marked as validation-only")
    matches = table[table["policy_id"].astype(str) == args.policy_id]
    if len(matches) != 1:
        raise ValueError(f"policy_id {args.policy_id!r} matched {len(matches)} rows; expected exactly one")
    row = matches.iloc[0]
    keys = [
        "min_available_detectors", "min_comparable_scores", "action_score_threshold",
        "no_action_score_threshold", "min_decision_agreement", "min_risk_score",
        "actionable_risk_levels_json", "risk_gate_mode", "risk_gate_order",
    ]
    cfg = {}
    for key in keys:
        if key not in row.index:
            continue
        value = row[key]
        if pd.isna(value):
            continue
        if key == "actionable_risk_levels_json":
            try:
                value = json.loads(str(value))
            except json.JSONDecodeError as exc:
                raise ValueError("invalid actionable_risk_levels_json in development summary") from exc
            key = "actionable_risk_levels"
        elif key in {"min_available_detectors", "min_comparable_scores"}:
            value = int(value)
        elif key in {"action_score_threshold", "no_action_score_threshold", "min_decision_agreement", "min_risk_score"}:
            value = float(value)
        elif key in {"risk_gate_mode", "risk_gate_order"}:
            value = str(value)
        cfg[key] = value
    if not cfg:
        raise ValueError("could not read policy configuration from the selected row")
    cf_panel_value = row.get("counterfactual_panel_available", True)
    if isinstance(cf_panel_value, str):
        cf_panel_available = cf_panel_value.strip().lower() in {"true", "1", "yes"}
    elif pd.isna(cf_panel_value):
        cf_panel_available = True
    else:
        cf_panel_available = bool(cf_panel_value)
    recovery_mode = str(row.get("recovery_mode", "full_sensitivity_with_counterfactual_panel"))
    document = {
        "collective_controller": {
            "enabled": True,
            "sample_partition": "test",
            "sample_size": 0,
            "counterfactual_verification": False,
            "reasoner": {"enabled": False},
            "decision_policy": cfg,
            "decision_sensitivity": {"enabled": False},
        },
        "selection_metadata": {
            "policy_id": args.policy_id,
            "selected_from_development_summary": str(source),
            "development_only_selection": True,
            "not_automatically_selected": True,
            "counterfactual_does_not_prove_correctness": True,
            "source_recovery_mode": recovery_mode,
            "counterfactual_panel_available_in_development": cf_panel_available,
            "development_selection_supported_by_gate_metrics_only": not cf_panel_available,
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    print(f"Exported explicitly requested policy {args.policy_id} to {out}")
    print("Review the development trade-offs before using this policy on held-out data.")
    if not cf_panel_available:
        print("WARNING: selected from gate-only recovered summaries; no development counterfactual panel was available.")
    return 0


def evaluate(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    states_path = run_dir / "collective_controller" / "collective_states.jsonl"
    decisions_path = run_dir / "collective_controller" / "collective_decisions.csv"
    if not states_path.is_file() or not decisions_path.is_file():
        raise FileNotFoundError(f"run needs both {states_path} and {decisions_path}")
    controller_summary_path = run_dir / "collective_controller" / "collective_summary.json"
    run_summary_path = run_dir / "summary.json"
    if not controller_summary_path.is_file() or not run_summary_path.is_file():
        raise FileNotFoundError("held-out evaluation requires collective_summary.json and the run's summary.json")
    controller_summary = json.loads(controller_summary_path.read_text(encoding="utf-8"))
    if controller_summary.get("sample_partition") != "test":
        raise ValueError("held-out evaluation requires a run produced with sample_partition: test")
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    integrity = run_summary.get("frozen_baseline_integrity", {})
    if integrity.get("status") != "passed" or integrity.get("verified_hashes") != integrity.get("expected_hashes"):
        raise ValueError("held-out run must have passed the frozen baseline integrity check")
    doc = yaml.safe_load(Path(args.policy_overlay).read_text(encoding="utf-8"))
    policy_config = doc.get("collective_controller", {}).get("decision_policy", doc.get("decision_policy", doc))
    if not isinstance(policy_config, dict):
        raise ValueError("policy overlay must contain a decision_policy mapping")
    state_records = load_state_records(states_path)
    decisions = pd.read_csv(decisions_path)
    labels: dict[int, int | None] = {}
    evaluation: dict[int, dict[str, Any]] = {}
    if len(decisions) != len(state_records):
        raise ValueError("held-out state and decision row counts differ")
    if "sample_role" not in decisions.columns or set(decisions["sample_role"].dropna().astype(str)) != {"full_test"}:
        raise ValueError("held-out evaluation requires sample_size: 0 so the full labeled test partition is evaluated")
    if "label" not in decisions.columns or pd.to_numeric(decisions["label"], errors="coerce").isin([0, 1]).sum() == 0:
        raise ValueError("held-out evaluation requires ground-truth labels in the separate evaluation table")
    for row in decisions.to_dict(orient="records"):
        wid = int(row["window_id"])
        label = row.get("label")
        labels[wid] = int(label) if pd.notna(label) and float(label) in (0.0, 1.0) else None
        evaluation[wid] = {
            "family": row.get("family"),
            "sample_role": row.get("sample_role"),
            "sample_partition": row.get("sample_partition", "test"),
            "run_id": row.get("run_id", run_dir.name),
        }
    rows, summary = evaluate_fixed_policy_records(state_records, labels, policy_config, evaluation)
    summary["source_run"] = str(run_dir)
    summary["source_run_id"] = run_dir.name
    summary["policy_overlay"] = str(Path(args.policy_overlay))
    summary["labels_used_for_policy_decisions"] = False
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / f"heldout_fixed_policy_{run_dir.name}.csv"
    json_path = outdir / f"heldout_fixed_policy_{run_dir.name}.json"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(f"Held-out fixed-policy evaluation complete for {run_dir.name}")
    print(f"Per-window: {csv_path}")
    print(f"Summary: {json_path}")
    print("No threshold grid was searched on this held-out run.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_aggregate = sub.add_parser("aggregate", help="aggregate sensitivity grid summaries from development runs")
    p_aggregate.add_argument("--development-runs", nargs="+", required=True, help="run directories, suite directories, or per-run summary CSVs")
    p_aggregate.add_argument("--output-dir", required=True)
    p_aggregate.add_argument("--min-runs", type=int, default=2)
    p_aggregate.set_defaults(func=aggregate)

    p_export = sub.add_parser("export-policy", help="export one explicitly selected policy row to a YAML overlay")
    p_export.add_argument("--development-summary", required=True, help="aggregated development CSV (preferred) or one run's sensitivity summary")
    p_export.add_argument("--policy-id", required=True)
    p_export.add_argument("--output", required=True)
    p_export.set_defaults(func=export_policy)

    p_evaluate = sub.add_parser("evaluate", help="apply one frozen policy to a held-out run, without sweeping thresholds")
    p_evaluate.add_argument("--run", required=True, help="held-out research_runs/<run_id> directory")
    p_evaluate.add_argument("--policy-overlay", required=True, help="YAML produced by export-policy or a reviewed equivalent")
    p_evaluate.add_argument("--output-dir", required=True)
    p_evaluate.set_defaults(func=evaluate)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

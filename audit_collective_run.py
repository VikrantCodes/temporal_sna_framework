#!/usr/bin/env python3
"""Read-only audit of a temporal_sna_framework research run.

Usage:
  python audit_collective_run.py research_runs/20261011T060410Z
  python audit_collective_run.py research_runs/20261011T060322Z research_runs/20261011T060410Z

Uses only the Python standard library. It does not rerun experiments or modify files.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any


EXPECTED = [
    "manifest.json",
    "summary.json",
    "collective_controller/collective_controller.json",
    "collective_controller/collective_summary.json",
    "collective_controller/collective_states.jsonl",
    "collective_controller/collective_decisions.csv",
    "collective_controller/state_memory.jsonl",
    "benchmark/plan.json",
    "benchmark/window_annotations.json",
]


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"__read_error__": f"{type(exc).__name__}: {exc}"}


def safe_float(value: Any) -> float | None:
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def read_jsonl(path: Path) -> tuple[list[Any], list[str]]:
    rows, errors = [], []
    if not path.exists():
        return rows, errors
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                errors.append(f"line {line_no}: {type(exc).__name__}: {exc}")
    return rows, errors


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.exists():
        return [], []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f)), []
    except Exception as exc:
        return [], [f"{type(exc).__name__}: {exc}"]


def count_nonempty(rows: list[dict[str, str]], key: str) -> Counter:
    return Counter((r.get(key) or "<missing>").strip() or "<missing>" for r in rows)


def key_paths(value: Any, path: str = "") -> list[str]:
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            here = f"{path}.{k}" if path else str(k)
            if str(k).lower() in {"label", "labels", "anomaly_types", "ground_truth", "groundtruth", "is_anomaly", "partitions"}:
                found.append(here)
            found.extend(key_paths(v, here))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            found.extend(key_paths(v, f"{path}[{i}]"))
    return found


def walk_integrity(obj: Any, path: str = "") -> list[tuple[str, Any]]:
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{path}.{k}" if path else str(k)
            kl = str(k).lower()
            if "integrity" in kl or "freeze" in kl or "hash" in kl:
                try:
                    rendered = json.dumps(v, ensure_ascii=False, default=str)
                except Exception:
                    rendered = repr(v)
                hits.append((here, rendered[:1200]))
            hits.extend(walk_integrity(v, here))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(walk_integrity(v, f"{path}[{i}]"))
    return hits


def audit_run(run_arg: str) -> int:
    root = Path(run_arg).expanduser().resolve()
    print("\n" + "=" * 88)
    print(f"RUN: {root}")
    print("=" * 88)
    if not root.exists() or not root.is_dir():
        print("ERROR: run directory does not exist.")
        print("No experiments were rerun and no files were modified.")
        return 2

    all_files = sorted(p for p in root.rglob("*") if p.is_file())
    print(f"Files found: {len(all_files)}")
    print("Key artifact presence:")
    missing = []
    for rel in EXPECTED:
        p = root / rel
        status = f"present ({p.stat().st_size} bytes)" if p.exists() else "not present"
        print(f"  {'[OK]' if p.exists() else '[--]'} {rel}: {status}")
        if rel in EXPECTED[:7] and not p.exists():
            missing.append(rel)

    # Summaries in root and stage subdirectories.
    json_summaries = []
    for p in all_files:
        if p.suffix.lower() == ".json" and ("summary" in p.name.lower() or p.name in {"manifest.json", "collective_controller.json"}):
            obj = load_json(p)
            if isinstance(obj, dict):
                json_summaries.append((p, obj))
    integrity_hits = []
    for p in all_files:
        if p.suffix.lower() == ".json":
            obj = load_json(p)
            if isinstance(obj, (dict, list)):
                integrity_hits.extend((str(p.relative_to(root)) + ":" + k, v) for k, v in walk_integrity(obj))
    print("\nRun summary / controller configuration status:")
    for p, obj in json_summaries:
        rel = str(p.relative_to(root))
        relevant = {k: obj[k] for k in (
            "run_id", "status", "enabled", "protocol", "sample_size", "benchmark_enabled",
            "frozen_baseline_integrity", "all_frozen_baseline_integrity_passed",
            "labels_excluded_from_collective_state", "evaluation_labels_available",
            "counterfactual_verification", "actions_executed", "agentic_enabled",
            "mitigation_comparison_enabled", "paired_mitigation_integrity"
        ) if k in obj}
        if "reasoner_stats" in obj:
            relevant["reasoner_stats"] = obj["reasoner_stats"]
        if "metrics" in obj:
            relevant["metrics"] = obj["metrics"]
        if "collective_controller" in obj and isinstance(obj["collective_controller"], dict):
            c = obj["collective_controller"]
            relevant["collective_controller"] = {k: c[k] for k in ("enabled", "status", "sample_size", "reasoner_stats", "actions_executed") if k in c}
        if relevant:
            print(f"  {rel}: {json.dumps(relevant, ensure_ascii=False, default=str)}")
    if integrity_hits:
        print("\nIntegrity-related fields:")
        for path, value in integrity_hits[:80]:
            print(f"  {path} = {value}")
    else:
        print("\nIntegrity-related fields: none found in JSON artifacts; verify the freeze manifest separately.")

    state_path = root / "collective_controller" / "collective_states.jsonl"
    states, state_errors = read_jsonl(state_path)
    print("\nCollective states:")
    if not state_path.exists():
        print("  No collective_states.jsonl found. The collective controller may be disabled, skipped, or writing to a different stage path.")
    else:
        wids = [s.get("window_id") for s in states if isinstance(s, dict)]
        duplicate_ids = [x for x, n in Counter(wids).items() if n > 1]
        leak_keys = []
        for i, state in enumerate(states):
            if isinstance(state, dict):
                for kp in key_paths(state):
                    # detector evidence may contain an ordinary detector field called label; report for manual review.
                    leak_keys.append(f"state[{i}].{kp}")
        print(f"  parsed_rows={len(states)} parse_errors={len(state_errors)} unique_window_ids={len(set(wids))} duplicate_window_ids={len(duplicate_ids)}")
        print(f"  possible_label_or_partition_keys={len(leak_keys)}")
        for item in leak_keys[:20]:
            print(f"    REVIEW {item}")
        if state_errors:
            for err in state_errors[:10]:
                print(f"    PARSE_ERROR {err}")
        if states:
            first = states[0] if isinstance(states[0], dict) else {}
            print(f"  first_state_top_level_keys={sorted(first.keys())}")
            print(f"  first_state_metadata={json.dumps(first.get('metadata', {}), ensure_ascii=False, default=str)[:1000]}")

    decision_path = root / "collective_controller" / "collective_decisions.csv"
    decisions, decision_errors = read_csv(decision_path)
    print("\nCollective decisions:")
    if not decision_path.exists():
        print("  No collective_decisions.csv found.")
    else:
        wids = [r.get("window_id", "") for r in decisions]
        attempted = [r for r in decisions if str(r.get("attempted_intervention", "")).lower() in {"true", "1"}]
        cf = [r for r in decisions if str(r.get("cf_evaluated", "")).lower() in {"true", "1"}]
        accepted_true = [r for r in cf if str(r.get("accepted", "")).lower() in {"true", "1"}]
        accepted_false = [r for r in cf if str(r.get("accepted", "")).lower() in {"false", "0"}]
        executed = [r for r in decisions if str(r.get("execution_performed", "")).lower() in {"true", "1"}]
        reductions = [safe_float(r.get("reduction_pct")) for r in cf]
        reductions = [v for v in reductions if v is not None]
        costs = [safe_float(r.get("intervention_cost")) for r in cf]
        costs = [v for v in costs if v is not None]
        print(f"  rows={len(decisions)} parse_errors={len(decision_errors)} unique_window_ids={len(set(wids))} duplicate_window_ids={len(wids)-len(set(wids))}")
        print(f"  policy_decisions={dict(count_nonempty(decisions, 'policy_decision'))}")
        print(f"  final_decisions={dict(count_nonempty(decisions, 'final_decision'))}")
        print(f"  statuses={dict(count_nonempty(decisions, 'status'))}")
        print(f"  selected_actions={dict(count_nonempty(decisions, 'selected_action_name'))}")
        print(f"  attempted_interventions={len(attempted)} counterfactual_evaluated={len(cf)} accepted={len(accepted_true)} rejected={len(accepted_false)} execution_performed={len(executed)}")
        if reductions:
            print(f"  reduction_pct: n={len(reductions)} mean={mean(reductions):.4f} median={median(reductions):.4f} negative_rate={sum(x < 0 for x in reductions)/len(reductions):.4f}")
        if costs:
            print(f"  intervention_cost: n={len(costs)} mean={mean(costs):.6f} median={median(costs):.6f}")
        print(f"  decision_csv_columns={list(decisions[0].keys()) if decisions else []}")
        if decision_errors:
            for err in decision_errors[:10]:
                print(f"    CSV_ERROR {err}")

    # Important sub-artifacts: detector and traditional/agentic result files.
    print("\nAgentic / detector / benchmark artifacts:")
    candidates = [p for p in all_files if any(token in p.name.lower() for token in (
        "agentic_summary", "agentic_decisions", "benchmark", "model_metrics", "test_metrics", "anomaly_type", "integrity"
    ))]
    for p in candidates[:100]:
        print(f"  {p.relative_to(root)} ({p.stat().st_size} bytes)")
    if len(candidates) > 100:
        print(f"  ... {len(candidates)-100} more")

    print("\nAudit conclusion:")
    controller_summary = root / "collective_controller" / "collective_summary.json"
    controller_json = root / "collective_controller" / "collective_controller.json"
    if controller_summary.exists() and state_path.exists() and decision_path.exists():
        s = load_json(controller_summary)
        status = s.get("status") if isinstance(s, dict) else None
        if status == "complete":
            print("  COLLECTIVE_ARTIFACTS_COMPLETE: summary, states and decisions are present.")
        else:
            print(f"  COLLECTIVE_STATUS_REVIEW: summary status={status!r}.")
        if isinstance(s, dict):
            rs = s.get("reasoner_stats", {})
            if isinstance(rs, dict):
                print(f"  LM_CALLS={rs.get('calls', 0)} SUCCESSES={rs.get('successes', 0)} FAILURES={rs.get('failures', 0)}")
            print(f"  LABELS_EXCLUDED={s.get('labels_excluded_from_collective_state')} COUNTERFACTUAL={s.get('counterfactual_verification')} ACTIONS_EXECUTED={s.get('actions_executed')}")
    else:
        print("  COLLECTIVE_ARTIFACTS_INCOMPLETE: one or more expected artifacts are missing; check collective_controller.json and run summary for skipped/disabled status.")
        if controller_json.exists():
            print(f"  controller_status_object={json.dumps(load_json(controller_json), ensure_ascii=False, default=str)[:1500]}")
    print("  This script is read-only; metrics above describe only the stored sample, not full-run population estimates.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", help="One or more research_runs/<run_id> directories")
    args = parser.parse_args()
    errors = 0
    for run_dir in args.run_dirs:
        errors += audit_run(run_dir) != 0
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Audit matched volume-changing and volume-preserving model-expansion suites.

This tool is read-only with respect to run artifacts. It verifies seed pairing,
injection IDs/windows, ground-truth annotation alignment, and per-record volume
preservation against the declared tolerance. It then compares saved test-split
metrics only when the run/family/window pairing is compatible.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

METRICS = ("roc_auc", "pr_auc", "precision", "recall", "f1", "false_alarm_rate")


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None


def as_float(value: Any) -> float | None:
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def seed_of(run_dir: Path, summary: dict[str, Any], manifest: dict[str, Any] | None) -> int | str:
    m = re.search(r"seed[_-]?(\d+)", run_dir.name, re.I)
    if m:
        return int(m.group(1))
    for obj in (summary, manifest or {}):
        for key in ("seed", "seed_value", "seed_override"):
            value = obj.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return run_dir.name


def normalized_effective_config(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return effective config with only expected paired differences normalized.

    The paired condition may change output root and injection-template wiring;
    actual injected records/labels are compared separately. All model, split,
    threshold and other protocol settings must otherwise match.
    """
    import copy
    config = (manifest or {}).get("config")
    if not isinstance(config, dict):
        return None
    result = copy.deepcopy(config)
    run_cfg = result.get("run")
    if isinstance(run_cfg, dict) and "artifact_root" in run_cfg:
        run_cfg["artifact_root"] = "<NORMALIZED_ARTIFACT_ROOT>"
    bench = result.get("benchmark")
    if isinstance(bench, dict):
        # The preserved overlay spells out injection_templates to toggle
        # preserve_volume; actual target windows and specs are checked from
        # benchmark/injections.json and window_annotations.json below.
        bench.pop("injection_templates", None)
    return result


def discover_runs(suite_root: Path) -> dict[int | str, dict[str, Any]]:
    result: dict[int | str, dict[str, Any]] = {}
    for summary_path in sorted(suite_root.rglob("summary.json")):
        if summary_path.parent == suite_root:
            continue
        summary = read_json(summary_path)
        if not isinstance(summary, dict):
            continue
        run_dir = summary_path.parent
        contract = read_json(run_dir / "execution_contract.json") or summary.get("execution_contract") or {}
        if not isinstance(contract, dict):
            contract = {}
        manifest = read_json(run_dir / "manifest.json") or {}
        if not contract and not isinstance(summary.get("models"), dict):
            continue
        seed = seed_of(run_dir, summary, manifest)
        if seed in result:
            raise ValueError(f"Duplicate run seed/key {seed!r} under {suite_root}")
        injections = read_json(run_dir / "benchmark" / "injections.json")
        annotations = read_json(run_dir / "benchmark" / "window_annotations.json")
        result[seed] = {
            "seed": seed, "run_dir": run_dir, "summary": summary, "contract": contract,
            "manifest": manifest if isinstance(manifest, dict) else None,
            "injections": injections if isinstance(injections, list) else None,
            "annotations": annotations if isinstance(annotations, list) else None,
            "metrics": read_metrics(run_dir / "evaluation" / "model_comparison.csv"),
        }
    return result


def read_metrics(path: Path) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    if not path.is_file():
        return result
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                model = str(row.get("model") or "").strip()
                split = str(row.get("split") or "").strip().lower()
                if not model or (split and split != "test"):
                    continue
                target = result.setdefault(model, {})
                for metric in METRICS:
                    aliases = (metric, "false_positive_rate", "fpr") if metric == "false_alarm_rate" else (metric,)
                    for key in aliases:
                        number = as_float(row.get(key))
                        if number is not None:
                            target[metric] = number
                            break
    except (OSError, UnicodeError, csv.Error):
        return {}
    return result


def _injection_key(record: dict[str, Any]) -> tuple[Any, ...]:
    # injection_id is stable across the paired preservation toggle. Include the
    # protocol-defining fields too, so a reused ID cannot mask altered targets.
    return (
        record.get("injection_id"), record.get("anomaly_type"), record.get("seed"),
        record.get("target_window"), record.get("start_window"), record.get("end_window"),
        record.get("severity"), record.get("mode"), record.get("duration_windows"),
        record.get("persist_windows"), record.get("partition"),
    )


def _record_map(records: list[dict[str, Any]]) -> dict[tuple[Any, ...], dict[str, Any]]:
    mapped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in records:
        if not isinstance(row, dict):
            continue
        key = _injection_key(row)
        if key in mapped:
            raise ValueError(f"Duplicate injection key: {key}")
        mapped[key] = row
    return mapped


def _edge_set(record: dict[str, Any]) -> set[tuple[str, str]]:
    """Return normalized realized edges for descriptive treatment comparison."""
    result: set[tuple[str, str]] = set()
    for edge in record.get("affected_edges", []) or []:
        if isinstance(edge, (list, tuple)) and len(edge) >= 2:
            result.add((str(edge[0]), str(edge[1])))
        elif isinstance(edge, dict) and edge.get("source") is not None and edge.get("target") is not None:
            result.add((str(edge["source"]), str(edge["target"])))
    return result


def _is_reductive_mode(record: dict[str, Any]) -> bool:
    family = str(record.get("anomaly_type", ""))
    mode = str(record.get("mode") or "")
    return (family, mode) in {
        ("COMMUNITY_PERTURBATION", "sparsify"),
        ("NETWORK_STRUCTURAL_CHANGE", "fragmentation"),
    }


def _edge_outcome_comparison(seed: int | str, primary: dict[str, Any], preserved: dict[str, Any]) -> dict[str, Any]:
    left = _edge_set(primary)
    right = _edge_set(preserved)
    union = left | right
    intersection = left & right
    return {
        "seed": seed,
        "injection_id": primary.get("injection_id"),
        "anomaly_type": primary.get("anomaly_type"),
        "target_window": primary.get("target_window"),
        "primary_affected_edge_count": len(left),
        "preserved_affected_edge_count": len(right),
        "shared_edge_count": len(intersection),
        "edge_jaccard": len(intersection) / len(union) if union else 1.0,
        "edge_realization_differs": left != right,
        "interpretation": "descriptive outcome; not a pairing failure by itself because volume preservation may require a different realized edge set",
    }


def _annotation_signature(rows: list[dict[str, Any]] | None) -> list[tuple[Any, ...]] | None:
    if rows is None:
        return None
    signature = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        signature.append((
            row.get("window_id"), int(row.get("positive", 0) or 0),
            tuple(sorted(str(x) for x in row.get("anomaly_types", []) or [])),
            tuple(sorted(str(x) for x in row.get("injection_ids", []) or [])),
            tuple(sorted(str(x) for x in row.get("partitions", []) or [])),
        ))
    return sorted(signature)


def audit_paired_suites(primary_root: Path, preserved_root: Path, tolerance: float) -> dict[str, Any]:
    primary_runs = discover_runs(primary_root)
    preserved_runs = discover_runs(preserved_root)
    issues: list[str] = []
    warnings: list[str] = []
    paired_runs: list[dict[str, Any]] = []
    metric_deltas: list[dict[str, Any]] = []
    volume_records: list[dict[str, Any]] = []
    realized_edge_outcomes: list[dict[str, Any]] = []

    if not primary_runs:
        issues.append(f"No per-run summaries found in primary suite: {primary_root}")
    if not preserved_runs:
        issues.append(f"No per-run summaries found in volume-preserved suite: {preserved_root}")
    if set(primary_runs) != set(preserved_runs):
        issues.append(
            "Seed/run keys differ: primary=" + repr(sorted(map(str, primary_runs)))
            + "; preserved=" + repr(sorted(map(str, preserved_runs)))
        )

    for seed in sorted(set(primary_runs) & set(preserved_runs), key=str):
        p = primary_runs[seed]
        v = preserved_runs[seed]
        prow = p["injections"]
        vrow = v["injections"]
        pair_issues: list[str] = []
        primary_config = normalized_effective_config(p.get("manifest"))
        preserved_config = normalized_effective_config(v.get("manifest"))
        configs_match = primary_config is not None and preserved_config is not None and primary_config == preserved_config
        if primary_config is None or preserved_config is None:
            pair_issues.append("effective_config_missing_from_manifest")
        elif not configs_match:
            pair_issues.append("effective_configs_differ_outside_expected_injection_templates_and_artifact_root")
        if prow is None or vrow is None:
            pair_issues.append("injection_records_missing")
            pmap, vmap = {}, {}
        else:
            pmap, vmap = _record_map(prow), _record_map(vrow)
            if set(pmap) != set(vmap):
                pair_issues.append("injection_ids_or_protocol_fields_differ")
            for key in sorted(set(pmap) & set(vmap), key=str):
                pr, vr = pmap[key], vmap[key]
                # Compare scenario-defining fields, not the realized edge set.
                # The volume-preserved treatment can legitimately change which
                # edges survive/are rewired. Edge differences are emitted as a
                # descriptive paired outcome below, not a protocol mismatch.
                for field in ("anomaly_type", "seed", "target_window", "start_window", "end_window", "severity", "mode", "duration_windows", "persist_windows", "partition", "affected_nodes", "ground_truth_label"):
                    if pr.get(field) != vr.get(field):
                        pair_issues.append(f"{key}:paired_field_mismatch:{field}")
                if not _is_reductive_mode(pr) and int(pr.get("n_events_injected", 0) or 0) != int(vr.get("n_events_injected", 0) or 0):
                    pair_issues.append(
                        f"{key}:realized_synthetic_event_count_differs:{pr.get('n_events_injected')}!={vr.get('n_events_injected')}"
                    )
                realized_edge_outcomes.append(_edge_outcome_comparison(seed, pr, vr))
                p_params = dict(pr.get("severity_params") or {})
                v_params = dict(vr.get("severity_params") or {})
                # These fields describe realized outputs of the treatment.
                # The paired conditions intentionally have different per-window
                # deltas and may use different structural rewirings. Core scenario
                # parameters and the common event-budget proposal still must match.
                outcome_keys = (
                    "volume_preservation_method",
                    "actual_removed_edges",
                    "actual_removed_bridges",
                    "per_window_volume_audit",
                    "observed_window_net_change",
                )
                for outcome_key in outcome_keys:
                    p_params.pop(outcome_key, None)
                    v_params.pop(outcome_key, None)
                if p_params != v_params:
                    pair_issues.append(f"{key}:severity_params_differ_outside_volume_preservation_outcomes")
                if bool(pr.get("preserve_volume", False)):
                    pair_issues.append(f"{key}:primary condition unexpectedly preserve_volume=true")
                if not bool(vr.get("preserve_volume", False)):
                    pair_issues.append(f"{key}:volume-preserved condition preserve_volume is not true")
                ratio = as_float(vr.get("volume_change_ratio"))
                success = vr.get("volume_preservation_success")
                if success is not True:
                    pair_issues.append(f"{key}:volume_preservation_success={success!r}")
                if ratio is None:
                    pair_issues.append(f"{key}:volume_change_ratio_missing_or_nonfinite")
                elif ratio > tolerance + 1e-12:
                    pair_issues.append(f"{key}:volume_change_ratio={ratio:.6f} exceeds tolerance={tolerance:.6f}")
                for label, r in (("primary", pr), ("preserved", vr)):
                    volume_records.append({
                        "seed": seed, "condition": label, "injection_id": r.get("injection_id"),
                        "anomaly_type": r.get("anomaly_type"), "target_window": r.get("target_window"),
                        "start_window": r.get("start_window"), "end_window": r.get("end_window"),
                        "preserve_volume": bool(r.get("preserve_volume", False)),
                        "events_added": int(r.get("n_events_injected", 0) or 0),
                        "baseline_events_removed": int(r.get("n_baseline_events_removed", 0) or 0),
                        "net_event_change": int(r.get("net_event_change", 0) or 0),
                        "baseline_events_in_window": int(r.get("baseline_events_in_window", 0) or 0),
                        "final_events_in_window": int(r.get("final_events_in_window", 0) or 0),
                        "max_per_window_relative_change": ratio if label == "preserved" else as_float(r.get("volume_change_ratio")),
                        "volume_preservation_success": r.get("volume_preservation_success"),
                        "per_window_volume_audit": r.get("severity_params", {}).get("per_window_volume_audit"),
                        "event_volume_budget": r.get("severity_params", {}).get("event_volume_budget"),
                    })

        p_sig, v_sig = _annotation_signature(p["annotations"]), _annotation_signature(v["annotations"])
        if p_sig is None or v_sig is None:
            pair_issues.append("ground_truth_window_annotations_missing")
        elif p_sig != v_sig:
            pair_issues.append("ground_truth_window_annotations_differ")

        p_contract = p["contract"] if isinstance(p["contract"], dict) else {}
        v_contract = v["contract"] if isinstance(v["contract"], dict) else {}
        p_models = p_contract.get("models", {}) if isinstance(p_contract.get("models"), dict) else {}
        v_models = v_contract.get("models", {}) if isinstance(v_contract.get("models"), dict) else {}
        if set(p_models) != set(v_models):
            pair_issues.append("model_rosters_differ")

        for model in sorted(set(p["metrics"]) & set(v["metrics"])):
            for metric in METRICS:
                pval = p["metrics"][model].get(metric)
                vval = v["metrics"][model].get(metric)
                if pval is not None and vval is not None:
                    metric_deltas.append({
                        "seed": seed, "model": model, "metric": metric,
                        "primary_test": pval, "volume_preserved_test": vval,
                        "delta_preserved_minus_primary": vval - pval,
                        "paired_protocol_compatible": not pair_issues,
                    })

        paired_runs.append({
            "seed": seed, "primary_run_dir": str(p["run_dir"]), "preserved_run_dir": str(v["run_dir"]),
            "primary_contract_status": p_contract.get("overall_status", p["summary"].get("status")),
            "preserved_contract_status": v_contract.get("overall_status", v["summary"].get("status")),
            "effective_config_equivalent_outside_expected_changes": configs_match,
            "primary_injection_count": len(prow or []), "preserved_injection_count": len(vrow or []),
            "primary_events_added": sum(int(r.get("n_events_injected", 0) or 0) for r in (prow or []) if isinstance(r, dict)),
            "primary_events_removed": sum(int(r.get("n_baseline_events_removed", 0) or 0) for r in (prow or []) if isinstance(r, dict)),
            "preserved_events_added": sum(int(r.get("n_events_injected", 0) or 0) for r in (vrow or []) if isinstance(r, dict)),
            "preserved_events_removed": sum(int(r.get("n_baseline_events_removed", 0) or 0) for r in (vrow or []) if isinstance(r, dict)),
            "preserved_net_event_change": sum(int(r.get("net_event_change", 0) or 0) for r in (vrow or []) if isinstance(r, dict)),
            "matched_injection_records": len(set(pmap) & set(vmap)),
            "target_labels_match": (p_sig == v_sig) if p_sig is not None and v_sig is not None else None,
            "pair_status": "FAIL" if pair_issues else "PASS",
            "issues": pair_issues,
        })
        issues.extend(f"seed={seed}:{issue}" for issue in pair_issues)

    # Summary paired metric deltas across seeds. These remain exploratory, and
    # deltas are not interpretation-valid unless every seed is paired cleanly.
    aggregate: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], list[float]] = {}
    for row in metric_deltas:
        if row["paired_protocol_compatible"]:
            by_key.setdefault((row["model"], row["metric"]), []).append(float(row["delta_preserved_minus_primary"]))
    for (model, metric), vals in sorted(by_key.items()):
        aggregate.append({
            "model": model, "metric": metric, "n_paired_seeds": len(vals),
            "mean_delta_preserved_minus_primary": round(statistics.mean(vals), 6),
            "sample_sd": round(statistics.stdev(vals), 6) if len(vals) > 1 else None,
            "per_seed_deltas": [round(v, 6) for v in vals],
        })

    all_volume = [r for r in volume_records if r["condition"] == "preserved"]
    ratios = [r["max_per_window_relative_change"] for r in all_volume if r["max_per_window_relative_change"] is not None]
    volume_summary = {
        "tolerance": tolerance,
        "preserved_record_count": len(all_volume),
        "passed_records": sum(r["volume_preservation_success"] is True and r["max_per_window_relative_change"] is not None and r["max_per_window_relative_change"] <= tolerance + 1e-12 for r in all_volume),
        "failed_records": sum(r["volume_preservation_success"] is not True or r["max_per_window_relative_change"] is None or r["max_per_window_relative_change"] > tolerance + 1e-12 for r in all_volume),
        "max_observed_per_window_relative_change": max(ratios) if ratios else None,
        "total_events_added": sum(r["events_added"] for r in all_volume),
        "total_baseline_events_removed": sum(r["baseline_events_removed"] for r in all_volume),
        "total_net_event_change": sum(r["net_event_change"] for r in all_volume),
        "interpretation": "Per-record max-per-window relative change and success flag are authoritative; nonzero net event totals are disclosed and are not by themselves a failure when the configured per-window tolerance is met.",
    }
    if volume_summary["preserved_record_count"] == 0:
        issues.append("No volume-preserved injection records could be audited")

    all_pairs_clean = bool(paired_runs) and all(p["pair_status"] == "PASS" for p in paired_runs) and not any("Seed/run keys differ" in i for i in issues)
    return {
        "schema_version": "temporal_sna_paired_model_suite_audit_v2",
        "primary_suite": str(primary_root.resolve()),
        "volume_preserved_suite": str(preserved_root.resolve()),
        "primary_seed_keys": sorted(map(str, primary_runs)),
        "volume_preserved_seed_keys": sorted(map(str, preserved_runs)),
        "paired_seed_count": len(paired_runs),
        "paired_protocol_compatible": all_pairs_clean,
        "volume_preservation": volume_summary,
        "paired_runs": paired_runs,
        "paired_test_metric_deltas": metric_deltas,
        "aggregate_paired_test_metric_deltas": aggregate,
        "realized_edge_outcomes": realized_edge_outcomes,
        "warnings": warnings,
        "issues": issues,
        "status": "PASS" if all_pairs_clean and volume_summary["failed_records"] == 0 else "FAIL",
        "interpretation_note": "This audit verifies paired protocol and configured volume tolerance. It does not establish that volume preservation alone caused metric changes, nor does it select a winning detector.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-suite", required=True, help="Volume-changing model suite root")
    parser.add_argument("--volume-preserved-suite", required=True, help="Paired suite root with preserve_volume enabled")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Expected maximum relative per-window event-volume delta (default 0.05)")
    parser.add_argument("--output-dir", required=True, help="Separate output directory; suite artifacts are read-only")
    args = parser.parse_args()
    if not 0 <= args.tolerance < 1:
        parser.error("--tolerance must be in [0, 1)")
    primary = Path(args.primary_suite).resolve()
    preserved = Path(args.volume_preserved_suite).resolve()
    if not primary.is_dir() or not preserved.is_dir():
        print(f"ERROR: both suite directories must exist. primary={primary}; preserved={preserved}", file=sys.stderr)
        return 2
    result = audit_paired_suites(primary, preserved, args.tolerance)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "paired_volume_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "paired_injection_volume_records.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(result["paired_runs"][0].keys()) if result["paired_runs"] else ["seed", "pair_status"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in result["paired_runs"]:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    with (out / "paired_model_metric_deltas.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["seed", "model", "metric", "primary_test", "volume_preserved_test", "delta_preserved_minus_primary", "paired_protocol_compatible"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["paired_test_metric_deltas"])
    with (out / "paired_realized_edge_outcomes.csv").open("w", newline="", encoding="utf-8") as stream:
        edge_fields = ["seed", "injection_id", "anomaly_type", "target_window", "primary_affected_edge_count", "preserved_affected_edge_count", "shared_edge_count", "edge_jaccard", "edge_realization_differs", "interpretation"]
        writer = csv.DictWriter(stream, fieldnames=edge_fields)
        writer.writeheader()
        writer.writerows(result["realized_edge_outcomes"])
    # Preserve all row details in JSON; the per-injection volume CSV is
    # reconstructed directly from the two read-only source suite directories.
    volume_csv = out / "volume_preservation_records.csv"
    volume_rows: list[dict[str, Any]] = []
    for run in result["paired_runs"]:
        for suite_label, run_dir_key in (("primary", "primary_run_dir"), ("preserved", "preserved_run_dir")):
            recs = read_json(Path(run[run_dir_key]) / "benchmark" / "injections.json") or []
            for rec in recs:
                if not isinstance(rec, dict):
                    continue
                ratio = as_float(rec.get("volume_change_ratio"))
                volume_rows.append({
                    "seed": run["seed"], "condition": suite_label, "injection_id": rec.get("injection_id"),
                    "anomaly_type": rec.get("anomaly_type"), "target_window": rec.get("target_window"),
                    "start_window": rec.get("start_window"), "end_window": rec.get("end_window"),
                    "preserve_volume": rec.get("preserve_volume"), "events_added": rec.get("n_events_injected"),
                    "baseline_events_removed": rec.get("n_baseline_events_removed"), "net_event_change": rec.get("net_event_change"),
                    "baseline_events_in_window": rec.get("baseline_events_in_window"), "final_events_in_window": rec.get("final_events_in_window"),
                    "max_per_window_relative_change": ratio, "volume_preservation_success": rec.get("volume_preservation_success"),
                    "per_window_volume_audit": json.dumps((rec.get("severity_params") or {}).get("per_window_volume_audit"), sort_keys=True),
                    "event_volume_budget": json.dumps((rec.get("severity_params") or {}).get("event_volume_budget"), sort_keys=True),
                })
    with volume_csv.open("w", newline="", encoding="utf-8") as stream:
        fields = ["seed", "condition", "injection_id", "anomaly_type", "target_window", "start_window", "end_window", "preserve_volume", "events_added", "baseline_events_removed", "net_event_change", "baseline_events_in_window", "final_events_in_window", "max_per_window_relative_change", "volume_preservation_success", "per_window_volume_audit", "event_volume_budget"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(volume_rows)

    print("PAIRED MODEL SUITE AUDIT:", result["status"])
    print("Paired seeds:", result["paired_seed_count"])
    print("Paired protocol compatible:", result["paired_protocol_compatible"])
    print("Volume preservation:", json.dumps(result["volume_preservation"], sort_keys=True))
    print("Aggregate paired test metric deltas:")
    for row in result["aggregate_paired_test_metric_deltas"]:
        print(f"  {row['model']} {row['metric']}: mean Δ={row['mean_delta_preserved_minus_primary']} n={row['n_paired_seeds']} SD={row['sample_sd']}")
    if result["warnings"]:
        print("Warnings:")
        for item in result["warnings"]:
            print(" -", item)
    if result["issues"]:
        print("Issues:")
        for item in result["issues"]:
            print(" -", item)
    print("Report directory:", out)
    print("Note: metric deltas are exploratory and must not be interpreted as causal unless the pairing checks pass.")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

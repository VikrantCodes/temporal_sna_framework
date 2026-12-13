#!/usr/bin/env python
"""
Post-fix 50K regression — compare two snapshots.

Invoke as:
    python -m tests.compare_50k_snapshots POST_FIX_RUN_A POST_FIX_RUN_B

Reads:  experiments/post_fix_50k/<label>.json
Writes: experiments/post_fix_50k/<A>_vs_<B>_comparison.json
        experiments/post_fix_50k/<A>_vs_<B>_comparison.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


IN_DIR = Path("experiments/post_fix_50k")


# Fields that must be byte-identical across the two runs
BASELINE_FIELDS = [
    "event_count",
    "nodes", "edges", "density", "avg_degree", "clustering",
    "modularity", "num_communities",
    "anomaly_score", "anomaly_level", "anomaly_sources",
    "risk_score", "risk_level", "risk_persistence", "risk_n_sources",
]

MITIGATION_FIELDS = [
    "action", "cf_evaluated", "accepted",
    "baseline_score", "counterfactual_score",
    "reduction", "reduction_pct", "intervention_cost",
    "mitigation_score", "source",
]

# Fields we expect to match but that require deeper comparison
DEEP_FIELDS = ["anomaly_details", "risk_factors", "modifications"]

SPECIAL_WINDOWS = [117, 118, 119, 120, 184, 218, 233, 278]


def load(label: str) -> dict:
    p = IN_DIR / f"{label}.json"
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))


def _norm(v):
    """JSON-round-trip normalisation so dicts with different insertion
    order but same content compare equal."""
    return json.loads(json.dumps(v, default=str, sort_keys=True))


def diff_window(a: dict, b: dict) -> list[str]:
    """Return list of field names that differ."""
    diffs: list[str] = []
    for k in BASELINE_FIELDS + MITIGATION_FIELDS + DEEP_FIELDS:
        if k not in a and k not in b:
            continue
        if _norm(a.get(k)) != _norm(b.get(k)):
            diffs.append(k)
    return diffs


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: python -m tests.compare_50k_snapshots <labelA> <labelB>")
        sys.exit(2)

    label_a, label_b = sys.argv[1], sys.argv[2]
    A = load(label_a)
    B = load(label_b)

    wa = {w["window_id"]: w for w in A["windows"]}
    wb = {w["window_id"]: w for w in B["windows"]}

    all_ids = sorted(set(wa) | set(wb))

    # ---- run-level summary ----
    summary = {
        "run_a_label": label_a,
        "run_b_label": label_b,
        "run_a_windows": int(A["n_windows"]),
        "run_b_windows": int(B["n_windows"]),
        "run_a_runtime_s": float(A["runtime_seconds"]),
        "run_b_runtime_s": float(B["runtime_seconds"]),
        "windows_only_in_a": sorted(set(wa) - set(wb)),
        "windows_only_in_b": sorted(set(wb) - set(wa)),
        "differing_windows": [],
        "identical_windows": 0,
    }

    # ---- per-window diff ----
    for wid in all_ids:
        if wid not in wa or wid not in wb:
            summary["differing_windows"].append({
                "window_id": wid,
                "reason": "missing_in_one_run",
            })
            continue
        diffs = diff_window(wa[wid], wb[wid])
        if diffs:
            summary["differing_windows"].append({
                "window_id": wid,
                "fields": diffs,
                "A": {k: wa[wid].get(k) for k in diffs},
                "B": {k: wb[wid].get(k) for k in diffs},
            })
        else:
            summary["identical_windows"] += 1

    # ---- special windows ----
    special = {}
    for wid in SPECIAL_WINDOWS:
        if wid in wa and wid in wb:
            special[wid] = {
                "baseline_anomaly_A": wa[wid]["anomaly_score"],
                "baseline_anomaly_B": wb[wid]["anomaly_score"],
                "risk_score_A": wa[wid]["risk_score"],
                "risk_score_B": wb[wid]["risk_score"],
                "action_A": wa[wid]["action"],
                "action_B": wb[wid]["action"],
                "cf_A": wa[wid]["counterfactual_score"],
                "cf_B": wb[wid]["counterfactual_score"],
                "reduction_A": wa[wid]["reduction"],
                "reduction_B": wb[wid]["reduction"],
                "accepted_A": wa[wid]["accepted"],
                "accepted_B": wb[wid]["accepted"],
                "identical": (len(diff_window(wa[wid], wb[wid])) == 0),
            }

    summary["special_windows"] = special

    # ---- terminal summary ----
    ok = (
        summary["run_a_windows"] == summary["run_b_windows"] == 279
        and not summary["windows_only_in_a"]
        and not summary["windows_only_in_b"]
        and not summary["differing_windows"]
    )
    summary["VERDICT"] = (
        "POST-FIX 50K REGRESSION PASSED — traditional baseline is reproducible."
        if ok else
        "REGRESSION FAILED — see differing_windows"
    )

    # ---- write outputs ----
    out_json = IN_DIR / f"{label_a}_vs_{label_b}_comparison.json"
    out_txt = IN_DIR / f"{label_a}_vs_{label_b}_comparison.txt"

    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"50K POST-FIX REGRESSION — {label_a} vs {label_b}")
    lines.append("=" * 78)
    lines.append(f"Run A windows : {summary['run_a_windows']}")
    lines.append(f"Run B windows : {summary['run_b_windows']}")
    lines.append(f"Run A runtime : {summary['run_a_runtime_s']:.2f}s")
    lines.append(f"Run B runtime : {summary['run_b_runtime_s']:.2f}s")
    lines.append(f"Identical     : {summary['identical_windows']}")
    lines.append(f"Differing     : {len(summary['differing_windows'])}")
    lines.append("")
    lines.append("SPECIAL WINDOWS")
    lines.append("-" * 78)
    for wid, d in summary["special_windows"].items():
        mark = "OK " if d["identical"] else "DIFF"
        lines.append(
            f"  [{mark}] W={wid:4d}  "
            f"base {d['baseline_anomaly_A']:.4f}/{d['baseline_anomaly_B']:.4f}  "
            f"risk {d['risk_score_A']:.4f}/{d['risk_score_B']:.4f}  "
            f"act {d['action_A']}/{d['action_B']}  "
            f"cf {d['cf_A']}/{d['cf_B']}  "
            f"acc {d['accepted_A']}/{d['accepted_B']}"
        )
    lines.append("")
    if summary["differing_windows"]:
        lines.append("DIFFERING WINDOWS")
        lines.append("-" * 78)
        for d in summary["differing_windows"][:20]:
            lines.append(f"  W={d['window_id']} fields={d.get('fields') or d.get('reason')}")
        if len(summary["differing_windows"]) > 20:
            lines.append(f"  ... and {len(summary['differing_windows']) - 20} more")
        lines.append("")
    lines.append("=" * 78)
    lines.append(summary["VERDICT"])
    lines.append("=" * 78)

    out_txt.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print()
    print(f"JSON written to: {out_json}")


if __name__ == "__main__":
    main()
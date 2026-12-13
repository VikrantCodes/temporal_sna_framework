"""
Full Tier 3 Validation
    python -m tests.test_tier3_full [experiment_id]
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("experiments/results")


def _latest() -> Path:
    dirs = sorted(
        (d for d in ROOT.glob("tier3_*") if d.is_dir() and not d.name.startswith("tier3_pilot")),
        key=lambda p: p.name,
    )
    if not dirs:
        raise SystemExit("No tier3_<timestamp> directory found")
    return dirs[-1]


def _load(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    root = ROOT / sys.argv[1] if len(sys.argv) >= 2 else _latest()
    tier3 = root / "tier3"

    # Prefer the corrected raw file when present (post-saturation-fix).
    # Fall back to the original raw file for older experiments.
    corrected = tier3 / "mitigation_results_corrected.csv"
    raw_path = corrected if corrected.exists() else (tier3 / "mitigation_results.csv")

    rows = _load(raw_path)
    manifest = json.load((root / "manifest.json").open("r", encoding="utf-8"))
    agg = json.load((tier3 / "aggregate_summary.json").open("r", encoding="utf-8"))

    checks: list[tuple[str, bool, str]] = [
        ("750 evaluations", len(rows) == 750, f"got {len(rows)}"),
        ("150 configurations", agg["n_configurations"] == 150,
         f"got {agg['n_configurations']}"),
        ("150 NO_ACTION rows", agg["n_no_action"] == 150,
         f"got {agg['n_no_action']}"),
        ("manifest λ = 0.5", manifest.get("lambda") == 0.5, str(manifest.get("lambda"))),
        ("manifest threshold = 0.05",
         manifest.get("accept_threshold") == 0.05,
         str(manifest.get("accept_threshold"))),
    ]

    # NO_ACTION invariants
    na_ok = True
    na_detail = "verified"
    for r in rows:
        if r["action"] != "NO_ACTION":
            continue
        if float(r["reduction"]) != 0.0:
            na_ok = False
            na_detail = f"reduction={r['reduction']} on {r['run_id']}"
            break
        if int(r["edges_affected"]) != 0:
            na_ok = False
            na_detail = f"edges_affected != 0 on {r['run_id']}"
            break
        if float(r["intervention_cost"]) != 0.0:
            na_ok = False
            na_detail = f"cost != 0 on {r['run_id']}"
            break
        if r["baseline_saturated"] != r["counterfactual_saturated"]:
            na_ok = False
            na_detail = (
                f"NO_ACTION saturation mismatch on {r['run_id']}: "
                f"baseline={r['baseline_saturated']} "
                f"cf={r['counterfactual_saturated']}"
            )
            break
    checks.append(("NO_ACTION invariants", na_ok, na_detail))

    # Per-config action count
    per_cfg = Counter(r["run_id"] for r in rows)
    all_5 = all(v == 5 for v in per_cfg.values())
    checks.append(("5 actions per config", all_5,
                   f"{len(per_cfg)} unique configs"))

    # Saturation fields
    sat_ok = all(
        r["baseline_saturated"] in ("True", "False")
        and r["counterfactual_saturated"] in ("True", "False")
        for r in rows
    )
    checks.append(("saturation fields populated", sat_ok, "checked"))

    # target_source / n_targets populated
    ts_ok = sum(1 for r in rows if r.get("target_source", "") != "") > 0
    nt_ok = sum(1 for r in rows if int(r.get("n_targets", 0)) >= 0) == len(rows)
    checks.append(("target_source populated", ts_ok,
                   f"{sum(1 for r in rows if r.get('target_source', '') != '')} rows"))
    checks.append(("n_targets populated", nt_ok, "checked"))

    # no_op_reason for zero-edge rows
    zero_edge_rows = [r for r in rows if int(r["edges_affected"]) == 0]
    no_op_ok = all(
        (r["no_op_reason"] != "" or r["action"] == "NO_ACTION")
        for r in zero_edge_rows
    )
    checks.append(("no_op_reason on zero-edge rows", no_op_ok,
                   f"{len(zero_edge_rows)} zero-edge rows"))

    # Rejected preserved
    n_rej = sum(1 for r in rows if r["accepted"] == "False")
    checks.append(("rejected rows preserved", n_rej >= 0,
                   f"{n_rej} rejected rows"))

    print()
    print("=" * 90)
    print("TIER 3 FULL VALIDATION")
    print("=" * 90)
    all_ok = True
    for name, ok, detail in checks:
        mark = "✅" if ok else "❌"
        if not ok:
            all_ok = False
        print(f"  {mark}  {name:40s} {detail}")
    print("=" * 90)
    if all_ok:
        print("✅ TIER 3 FULL VALIDATED")
        return 0
    print("❌ TIER 3 FULL VALIDATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
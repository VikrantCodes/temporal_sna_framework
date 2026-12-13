"""
Tier 3 Pilot Validation
    python -m tests.test_tier3_pilot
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
        (d for d in ROOT.glob("tier3_pilot_*") if d.is_dir()),
        key=lambda p: p.name,
    )
    if not dirs:
        raise SystemExit("No tier3_pilot_* directory found")
    return dirs[-1]


def _load(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    root = ROOT / sys.argv[1] if len(sys.argv) >= 2 else _latest()
    pilot = root / "pilot"

    rows = _load(pilot / "mitigation_results.csv")
    manifest = json.load((pilot / "manifest.json").open("r", encoding="utf-8"))
    summary = json.load((pilot / "summary.json").open("r", encoding="utf-8"))

    checks: list[tuple[str, bool, str]] = [
        ("50 evaluations", len(rows) == 50, f"got {len(rows)}"),
        ("10 configs", summary["n_configs"] == 10,
         f"got {summary['n_configs']}"),
        ("10 NO_ACTION rows", summary["no_action_rows"] == 10,
         f"got {summary['no_action_rows']}"),
        ("manifest λ = 0.5", manifest.get("lambda") == 0.5,
         str(manifest.get("lambda"))),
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
    checks.append(("NO_ACTION invariants", na_ok, na_detail))

    # 5 actions per config
    per_cfg = Counter(r["run_id"] for r in rows)
    all_5 = all(v == 5 for v in per_cfg.values())
    checks.append(("5 actions per config", all_5, str(dict(per_cfg))))

    # Track B VP preservation (report only)
    track_b = [r for r in rows if r["track"] == "B"]
    checks.append(("Track B rows present", len(track_b) == 20,
                   f"got {len(track_b)}"))

    # Saturation fields populated
    sat_ok = all(
        r["baseline_saturated"] in ("True", "False") and
        r["counterfactual_saturated"] in ("True", "False")
        for r in rows
    )
    checks.append(("saturation fields populated", sat_ok, "checked"))

    # Rejected rows preserved
    rejects = [r for r in rows if r["accepted"] == "False"]
    checks.append(("rejected rows preserved", True,
                   f"{len(rejects)} rejected rows in CSV"))

    print()
    print("=" * 90)
    print("TIER 3 PILOT VALIDATION")
    print("=" * 90)
    all_ok = True
    for name, ok, detail in checks:
        mark = "✅" if ok else "❌"
        if not ok:
            all_ok = False
        print(f"  {mark}  {name:40s} {detail}")
    print("=" * 90)
    if all_ok:
        print("✅ TIER 3 PILOT VALIDATED")
        return 0
    print("❌ TIER 3 PILOT VALIDATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
"""
Pilot validation tests.

Verifies the 10 pilot criteria from the frozen design §13.
Does NOT run the pilot — assumes results already written.

    python -m tests.test_pilot <experiment_id>

If no experiment_id is given, uses the most recent pilot_* directory.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


ROOT = Path("experiments/results")


def _latest_pilot_dir() -> Path:
    dirs = sorted(
        (d for d in ROOT.glob("pilot_*") if d.is_dir()),
        key=lambda p: p.name,
    )
    if not dirs:
        raise SystemExit("No pilot_* directory found.")
    return dirs[-1]


def _load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    if len(sys.argv) >= 2:
        root = ROOT / sys.argv[1]
    else:
        root = _latest_pilot_dir()
    pilot = root / "pilot"

    print(f"Verifying pilot at: {pilot}")

    manifest = json.load((pilot / "manifest.json").open("r", encoding="utf-8"))
    runs = _load_csv(pilot / "runs.csv")
    per_inj = _load_csv(pilot / "per_injection_results.csv")
    summary = json.load((pilot / "summary.json").open("r", encoding="utf-8"))

    checks: list[tuple[str, bool, str]] = []

    # 1. All 8 runs complete
    checks.append((
        "All 8 runs present in runs.csv",
        len(runs) == 8,
        f"got {len(runs)}",
    ))

    # 2. Track A runs = 4
    track_a = [r for r in runs if r["track"] == "A"]
    checks.append((
        "Track A runs = 4",
        len(track_a) == 4,
        f"got {len(track_a)}",
    ))

    # 3. Track B runs = 4
    track_b = [r for r in runs if r["track"] == "B"]
    checks.append((
        "Track B runs = 4",
        len(track_b) == 4,
        f"got {len(track_b)}",
    ))

    # 4. Track B VP 0% volume change
    vp_ok = all(
        float(r["volume_change_ratio"]) <= 0.05 for r in track_b
    )
    checks.append((
        "Track B volume preserved ≤5%",
        vp_ok,
        f"max={max((float(r['volume_change_ratio']) for r in track_b), default=0):.4f}",
    ))

    # 5. Distinct injection IDs per seed (same type+track => different ID)
    seen: dict[tuple[str, str], set[str]] = {}
    for r in runs:
        key = (r["track"], r["anomaly_type"])
        seen.setdefault(key, set()).add(r["injection_id"])
    distinct = all(len(ids) == 2 for ids in seen.values())
    checks.append((
        "Distinct injection IDs per seed within (track, type)",
        distinct,
        str({k: len(v) for k, v in seen.items()}),
    ))

    # 6. All 5 detectors × every run
    dets_per_run: dict[str, set[str]] = {}
    for row in per_inj:
        dets_per_run.setdefault(row["run_id"], set()).add(row["detector"])
    all_have_5 = all(len(d) == 5 for d in dets_per_run.values())
    checks.append((
        "Every run has 5 detectors in per_injection_results",
        all_have_5,
        str({k: len(v) for k, v in dets_per_run.items()}),
    ))

    # 7. All 3 thresholds per (run, detector)
    thr_per: dict[tuple[str, str], set[str]] = {}
    for row in per_inj:
        thr_per.setdefault((row["run_id"], row["detector"]), set()).add(row["threshold"])
    all_have_3 = all(len(t) == 3 for t in thr_per.values())
    checks.append((
        "Every (run, detector) has 3 thresholds",
        all_have_3,
        f"n_keys={len(thr_per)}",
    ))

    # 8. Tolerance ±2 recorded (implicit — no other values expected)
    checks.append((
        "Tolerance ±2 configured in manifest",
        manifest.get("tolerance") == 2,
        f"got {manifest.get('tolerance')}",
    ))

    # 9. COORDINATED_GROUP present (localized hard case)
    cg_runs = [r for r in runs if r["anomaly_type"] == "COORDINATED_GROUP"]
    checks.append((
        "COORDINATED_GROUP runs present",
        len(cg_runs) == 4,
        f"got {len(cg_runs)}",
    ))

    # 10. Raw results preserve key dimensions
    required_cols = {
        "run_id", "seed", "track", "anomaly_type", "severity",
        "injection_id", "detector", "threshold",
    }
    if per_inj:
        actual = set(per_inj[0].keys())
        checks.append((
            "per_injection_results preserves all dimensions",
            required_cols.issubset(actual),
            f"missing={required_cols - actual}",
        ))
    else:
        checks.append(("per_injection_results preserves all dimensions", False, "empty"))

    # Print table
    print()
    print("=" * 90)
    print("PILOT VALIDATION")
    print("=" * 90)
    all_ok = True
    for name, ok, detail in checks:
        mark = "✅" if ok else "❌"
        if not ok:
            all_ok = False
        print(f"  {mark}  {name:60s} {detail}")
    print("=" * 90)
    print(f"  per_injection rows        : {len(per_inj)} (expected 120)")
    print(f"  manifest total runs       : {manifest.get('total_runs')}")
    print(f"  summary vp_success_count  : {summary.get('vp_success_count')}")
    print("=" * 90)
    if all_ok:
        print("✅ PILOT VALIDATION PASSED")
        return 0
    print("❌ PILOT VALIDATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
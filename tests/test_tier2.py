"""
Tier 2 validation.
    python -m tests.test_tier2 [experiment_id]
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


ROOT = Path("experiments/results")


def _latest_tier2_dir() -> Path:
    dirs = sorted(
        (d for d in ROOT.glob("tier2_*") if d.is_dir()),
        key=lambda p: p.name,
    )
    if not dirs:
        raise SystemExit("No tier2_* directory found.")
    return dirs[-1]


def _load_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    root = ROOT / sys.argv[1] if len(sys.argv) >= 2 else _latest_tier2_dir()
    tier2 = root / "tier2"
    print(f"Verifying: {root}")

    manifest = json.load((root / "manifest.json").open("r", encoding="utf-8"))
    per_inj = _load_csv(tier2 / "per_injection_results.csv")
    structural = _load_csv(tier2 / "structural_effect.csv")
    fusion = _load_csv(tier2 / "fusion_retention.csv")
    track_cmp = _load_csv(tier2 / "track_comparison.csv")
    threshold = _load_csv(tier2 / "threshold_study.csv")
    det_by_type = _load_csv(tier2 / "detector_by_anomaly_type.csv")
    summary = json.load((tier2 / "aggregate_summary.json").open("r", encoding="utf-8"))

    checks = [
        ("manifest.kind == tier2",
         manifest.get("kind") == "tier2", str(manifest.get("kind"))),
        ("150 runs in manifest",
         manifest.get("total_runs") == 150, str(manifest.get("total_runs"))),
        ("0 failures in manifest",
         manifest.get("total_failures") == 0, str(manifest.get("total_failures"))),
        ("per_injection rows == 2250",
         len(per_inj) == 2250, f"got {len(per_inj)}"),
        ("threshold_study rows == 2250",
         len(threshold) == 2250, f"got {len(threshold)}"),
        ("fusion_retention rows == 150",
         len(fusion) == 150, f"got {len(fusion)}"),
        ("detector_by_anomaly_type non-empty",
         len(det_by_type) > 0, f"got {len(det_by_type)}"),
        ("track_comparison non-empty",
         len(track_cmp) > 0, f"got {len(track_cmp)}"),
        ("VP success == 60",
         summary.get("vp_success") == 60, str(summary.get("vp_success"))),
        ("Track A count == 90",
         summary.get("by_track", {}).get("A") == 90, str(summary.get("by_track"))),
    ]

    print()
    print("=" * 90)
    print("TIER 2 VALIDATION")
    print("=" * 90)
    all_ok = True
    for name, ok, detail in checks:
        mark = "✅" if ok else "❌"
        if not ok:
            all_ok = False
        print(f"  {mark}  {name:45s} {detail}")
    print("=" * 90)

    if all_ok:
        print("✅ TIER 2 VALIDATION PASSED")
        return 0
    print("❌ TIER 2 VALIDATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
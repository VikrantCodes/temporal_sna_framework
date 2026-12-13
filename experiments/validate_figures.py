"""
Tier 2 Figure Validation
========================
Verifies all 8 figures were generated, are non-empty, and match the
expected filenames.

Run:
    python -m experiments.validate_figures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image


EXPERIMENT_ID = "tier2_20260918_150946_9ebc66"
FIGDIR = Path("experiments/results") / EXPERIMENT_ID / "figures"

EXPECTED = [
    "01_detector_f1_threshold.png",
    "02_detector_anomaly_heatmap.png",
    "03_track_A_vs_B_delta_f1.png",
    "04_threshold_tradeoff.png",
    "05_severity_response.png",
    "06_fusion_retention.png",
    "07_structural_signatures.png",
    "08_pre_event_vs_causal.png",
]


def main() -> int:
    print("=" * 90)
    print("TIER 2 FIGURE VALIDATION")
    print("=" * 90)

    checks: list[tuple[str, bool, str]] = []

    for fname in EXPECTED:
        p = FIGDIR / fname
        exists = p.exists()
        if exists:
            try:
                img = Image.open(p)
                size = img.size
                ok = size[0] > 200 and size[1] > 200
                detail = f"{size[0]}x{size[1]}  {p.stat().st_size} bytes"
            except Exception as e:
                ok = False
                detail = f"failed to open: {e}"
        else:
            ok = False
            detail = "missing"
        checks.append((fname, exists and ok, detail))

    manifest = FIGDIR / "figure_manifest.json"
    checks.append((
        "figure_manifest.json",
        manifest.exists(),
        "present" if manifest.exists() else "missing",
    ))

    if manifest.exists():
        try:
            data = json.load(manifest.open("r", encoding="utf-8"))
            n_figs = len(data.get("figures", []))
            checks.append((
                "manifest lists 8 figures",
                n_figs == 8,
                f"got {n_figs}",
            ))
        except Exception as e:
            checks.append(("manifest parses", False, str(e)))
    else:
        checks.append(("manifest parses", False, "no manifest"))

    print()
    all_ok = True
    for name, ok, detail in checks:
        mark = "✅" if ok else "❌"
        if not ok:
            all_ok = False
        print(f"  {mark}  {name:42s} {detail}")
    print("=" * 90)

    if all_ok:
        print("✅ TIER 2 FIGURES VALIDATED")
        return 0
    print("❌ VALIDATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""Preflight the complete local decision-sensitivity patch before costly runs."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = (
    Path("app/research/decision_sensitivity.py"),
    Path("app/research/collective_runtime.py"),
    Path("app/research/decision_policy.py"),
    Path("app/research/action_selection.py"),
    Path("app/research/controller.py"),
    Path("tests/research/test_decision_sensitivity.py"),
    Path("analyze_decision_sensitivity.py"),
    Path("collective_state_sensitivity_overlay.yaml"),
)


def main() -> int:
    missing = [str(p) for p in REQUIRED if not (ROOT / p).is_file()]
    if missing:
        print("PATCH INSTALL CHECK: FAILED")
        print("Missing required files (extract the ENTIRE patch ZIP into the project root):")
        for item in missing:
            print(f"  - {item}")
        return 2

    runtime_text = (ROOT / "app/research/collective_runtime.py").read_text(encoding="utf-8")
    if "from app.research.decision_sensitivity import sweep_policy_states" not in runtime_text:
        print("PATCH INSTALL CHECK: FAILED")
        print("collective_runtime.py is not the sensitivity-enabled version from the complete patch.")
        return 2

    try:
        sensitivity = importlib.import_module("app.research.decision_sensitivity")
        importlib.import_module("analyze_decision_sensitivity")
    except Exception as exc:
        print("PATCH INSTALL CHECK: FAILED")
        print(f"Python import failed: {type(exc).__name__}: {exc}")
        return 2

    overlay = (ROOT / "collective_state_sensitivity_overlay.yaml").read_text(encoding="utf-8")
    if "decision_sensitivity:" not in overlay or "enabled: true" not in overlay:
        print("PATCH INSTALL CHECK: FAILED")
        print("The development overlay does not enable decision_sensitivity.")
        return 2

    variants = sensitivity.make_policy_grid()
    print("PATCH INSTALL CHECK: PASSED")
    print(f"Project root: {ROOT}")
    print(f"Sensitivity module: {(ROOT / 'app/research/decision_sensitivity.py').resolve()}")
    print(f"Policy variants in default grid: {len(variants)} (expected 810)")
    if len(variants) != 810:
        print("WARNING: default grid count differs from 810; review the installed code and configuration.")
    print("Now run targeted tests before starting a benchmark.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

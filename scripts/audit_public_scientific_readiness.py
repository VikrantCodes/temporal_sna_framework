#!/usr/bin/env python3
"""Rebuild the public replay scientific-readiness gate from recorded artifacts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.research.public_run_integrity import build_public_scientific_readiness  # noqa: E402


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, help="Suite root created by run_public_dataset_realtime_simulation.py")
    parser.add_argument("--output", default=None, help="Output JSON path; defaults to <suite>/scientific_readiness_audit.json")
    args = parser.parse_args()
    suite_root = Path(args.suite).expanduser().resolve()
    manifest_path = suite_root / "public_dataset_run_manifest.json"
    if not suite_root.is_dir():
        parser.error(f"suite directory not found: {suite_root}")
    manifest = read_json(manifest_path)
    if not manifest:
        parser.error(f"public run manifest missing/invalid: {manifest_path}")
    dataset_info = dict(manifest.get("dataset", {}) or {})
    dataset_info.setdefault("name", "SNAP CollegeMsg")
    dataset_info["native_anomaly_labels_available"] = False
    agent_probe = dict(manifest.get("agentic_probe", {}) or {})
    twin = dict(manifest.get("topology_digital_twin", {}) or {})
    lock_ref = dict(manifest.get("confirmatory_holdout_lock", {}) or {})
    lock_path_value = lock_ref.get("path")
    holdout_lock = read_json(Path(str(lock_path_value))) if lock_path_value and Path(str(lock_path_value)).is_file() else None
    report = build_public_scientific_readiness(
        suite_root,
        dataset_info=dataset_info,
        agent_probe=agent_probe,
        topology_twin_report=twin,
        holdout_lock=holdout_lock,
        run_summary=dict(manifest.get("suite_summary", {}) or {}),
    )
    out = Path(args.output).expanduser().resolve() if args.output else suite_root / "scientific_readiness_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"PUBLIC SCIENTIFIC READINESS: {report['status']}")
    print(f"Native anomaly labels: {report['natural_anomaly_detection']['status']}")
    print(f"Learned risk: {report['learned_risk']['status']}")
    print(f"Mitigation: {report['mitigation']['status']}")
    print(f"AI Twin: {report['topology_ai_twin']['status']}")
    print(f"Confirmatory holdout: {report['confirmatory_holdout']['status']}")
    print(f"Agent inference: {report['agentic_inference']['status']} calls={report['agentic_inference']['total_llm_calls']} successful={report['agentic_inference']['total_successful_llm_actions']} fallback={report['agentic_inference']['total_fallback_calls']}")
    print(f"Report: {out}")
    print("A BLOCKED status is expected unless independently sourced labels, a passing Twin skill interval and the one-shot holdout gates are actually evidenced.")
    return 0 if report["status"] in {"READY_FOR_INDEPENDENT_SCIENTIFIC_REVIEW"} else 2


if __name__ == "__main__":
    raise SystemExit(main())

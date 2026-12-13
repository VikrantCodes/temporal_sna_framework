#!/usr/bin/env python3
"""Preflight a research config/overlay before running expensive benchmarks."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

from app.research.orchestrator import ResearchOrchestrator
from app.research.protocol_guard import validate_research_config


def check_manifest(config: dict) -> dict:
    manifest_path = Path(config.get("frozen_baseline", {}).get(
        "manifest", "experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json"
    ))
    if not manifest_path.is_file():
        return {"status": "missing_manifest", "manifest": str(manifest_path)}
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = doc.get("hashes_sha256", {})
    mismatches = []
    verified = 0
    for raw_path, wanted in expected.items():
        path = Path(str(raw_path).replace("\\", "/"))
        if not path.is_file():
            mismatches.append({"path": str(path), "expected": wanted, "actual": "<MISSING>"})
            continue
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        actual = h.hexdigest()
        verified += 1
        if actual != wanted:
            mismatches.append({"path": str(path), "expected": wanted, "actual": actual})
    return {
        "status": "passed" if not mismatches else "failed",
        "manifest": str(manifest_path),
        "expected_hashes": len(expected),
        "verified_hashes": verified,
        "mismatches": mismatches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="app/config/research.yaml")
    parser.add_argument("--overlay", action="append", default=[])
    parser.add_argument("--benchmark", choices=["auto", "on", "off"], default="on")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args()
    config = ResearchOrchestrator.load_config(Path(args.config), overlays=[Path(x) for x in args.overlay])
    protocol = validate_research_config(config, benchmark_mode=args.benchmark, max_windows=args.max_windows)
    integrity = {"status": "skipped"} if args.skip_hash_check else check_manifest(config)
    report = {"protocol": protocol, "frozen_baseline_integrity": integrity}
    print(json.dumps(report, indent=2, sort_keys=True))
    if integrity["status"] == "failed" or integrity["status"] == "missing_manifest":
        return 2
    print("RESEARCH PREFLIGHT: PASSED")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

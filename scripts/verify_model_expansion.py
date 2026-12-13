#!/usr/bin/env python3
"""Preflight the opt-in expanded ML/DL/GNN research comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.models.registry import list_models
from app.research.orchestrator import ResearchOrchestrator, include_in_collective_evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overlay", default="research_model_expansion_overlay.yaml")
    parser.add_argument("--config", default="app/config/research.yaml")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    overlay = (root / args.overlay).resolve()
    config_path = (root / args.config).resolve()
    if not overlay.is_file() or not config_path.is_file():
        print(f"ERROR: config/overlay file missing: config={config_path}, overlay={overlay}")
        return 2
    config = ResearchOrchestrator.load_config(config_path, overlays=[overlay])
    models = list_models()
    registry = {m["name"]: m for m in models}
    configured = config.get("models", {}) or {}
    missing = sorted(set(registry) - set(configured))
    disabled = sorted(name for name in registry if not configured.get(name, {}).get("enabled", False))
    failures = []
    if missing:
        failures.append(f"models absent from effective config: {missing}")
    if disabled:
        failures.append(f"registry models not enabled by overlay: {disabled}")
    if include_in_collective_evidence("traditional.fusion"):
        failures.append("derived traditional.fusion is incorrectly eligible to vote")
    if not config.get("collective_controller", {}).get("decision_sensitivity", {}).get("enabled", False):
        failures.append("decision sensitivity is not enabled in the profile")
    print(json.dumps({
        "config": str(config_path), "overlay": str(overlay),
        "registered_model_count": len(registry),
        "models": [{"name": name, "family": registry[name]["family"],
                    "enabled": configured.get(name, {}).get("enabled", False),
                    "feature_view": configured.get(name, {}).get("feature_view", "graph_snapshots" if registry[name]["family"] == "gnn" else "core")}
                   for name in sorted(registry)],
        "traditional_fusion_excluded_from_collective_vote": not include_in_collective_evidence("traditional.fusion"),
        "status": "PASS" if not failures else "FAIL", "failures": failures,
    }, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

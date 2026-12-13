#!/usr/bin/env python3
"""Run the controlled synthetic mitigation outcome study (not a real-world causal study)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.research.synthetic_mitigation_outcomes import run_synthetic_mitigation_outcome_study


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="research_runs/synthetic_mitigation_outcome_study")
    parser.add_argument("--seeds", default="1701,1801,1901,2001,2101,2201,2301,2401,2501,2601")
    parser.add_argument("--nodes", type=int, default=120)
    parser.add_argument("--target-fraction", type=float, default=0.05)
    parser.add_argument("--benign-cost-weight", type=float, default=1.0)
    args = parser.parse_args()
    try:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        report = run_synthetic_mitigation_outcome_study(
            args.output_dir, seeds=seeds, n_nodes=args.nodes,
            max_target_fraction=args.target_fraction, benign_cost_weight=args.benign_cost_weight,
        )
    except Exception as exc:
        print(f"SYNTHETIC MITIGATION OUTCOME STUDY FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"SYNTHETIC MITIGATION OUTCOME STUDY: {report['status']}")
    for action, row in report["summary"].items():
        print(f"{action}: utility={row['utility']['mean']:.4f} CI95={row['utility']['bootstrap_ci_95']} attack_reduction={row['attack_load_reduction']['mean']:.4f} benign_loss={row['benign_edge_loss_fraction']['mean']:.4f}")
    print("Real-world causal effectiveness: NOT ESTABLISHED (controlled simulator only)")
    print(f"Report: {Path(args.output_dir).resolve() / 'synthetic_mitigation_outcomes.json'}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

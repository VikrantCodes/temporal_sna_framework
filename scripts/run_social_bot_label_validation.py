#!/usr/bin/env python3
"""Evaluate a locally downloaded, native-labelled social bot account bundle."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.research.social_bot_label_validation import validate_social_bot_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/public/mgtab_normalized")
    parser.add_argument("--output-dir", default="research_runs/social_bot_native_label_validation")
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    try:
        report = validate_social_bot_bundle(args.data_dir, args.output_dir, seed=args.seed)
    except Exception as exc:
        print(f"SOCIAL BOT LABEL VALIDATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"SOCIAL BOT NATIVE-LABEL VALIDATION: {report['status']}")
    print(f"Dataset: {report['dataset']['dataset_name']} | labelled nodes: {report['known_label_rows']} / {report['source_node_rows']}")
    print("Scope: native account-level bot labels; not temporal event anomaly validation")
    print(f"Report: {Path(args.output_dir).resolve() / 'social_bot_native_label_validation.json'}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

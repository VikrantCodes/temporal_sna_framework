#!/usr/bin/env python3
"""Create a code/data/config provenance manifest before a research run."""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.research.provenance_manifest import build_provenance_manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--output", required=True)
    parser.add_argument("--input", action="append", default=[], help="Input file; repeat for multiple files")
    parser.add_argument("--config", action="append", default=[], help="Base config/overlay; repeat in effective order")
    parser.add_argument("--seed", action="append", type=int, default=[])
    parser.add_argument("--run-id")
    parser.add_argument("--split-json", help="Path to operator-authored train/validation/test boundary JSON")
    parser.add_argument("--claim", action="append", default=[], help="Descriptive claim as KEY=VALUE; claim is recorded, not validated")
    parser.add_argument("--command-arg", action="append", default=[], help="Exact run argument; repeat to preserve argument order")
    args = parser.parse_args(argv)
    root = Path(args.project_root).expanduser().resolve()
    split = {}
    if args.split_json:
        path = Path(args.split_json).expanduser().resolve()
        if not path.is_file():
            parser.error(f"split JSON does not exist: {path}")
        split = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(split, dict):
            parser.error("--split-json must contain a JSON object")
    claims = {}
    for item in args.claim:
        if "=" not in item:
            parser.error(f"--claim must be KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if not key.strip():
            parser.error("--claim key cannot be blank")
        claims[key.strip()] = value
    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = root / output
    manifest = build_provenance_manifest(
        root, input_files=args.input, config_files=args.config, output_dir=output.parent,
        run_id=args.run_id, seed_roster=args.seed, declared_splits=split,
        declared_command=args.command_arg, claims=claims,
    )
    manifest["output_path"] = str(output.resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PROVENANCE_MANIFEST_WRITTEN", "output": str(output.resolve()), "code_files_hashed": manifest["code_snapshot"]["file_count"], "input_files": manifest["input_files"], "config_files": manifest["config_files"], "scientific_status": manifest["scientific_status"]}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

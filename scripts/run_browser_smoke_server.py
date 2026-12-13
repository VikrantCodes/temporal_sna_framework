"""Start the Temporal SNA web app with a separate, bounded smoke configuration."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn

from scripts.prepare_browser_smoke_config import prepare_smoke_config
from app.api.server import create_app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--max-events", type=int, default=1000)
    parser.add_argument("--max-windows", type=int, default=4)
    parser.add_argument("--reset-db", action="store_true", help="Reset only .patch_staging/browser_smoke.sqlite and its WAL/SHM files")
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Smoke server binds only to loopback for safety")
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")

    root = args.project_root.resolve()
    os.chdir(root)
    config_path = prepare_smoke_config(
        root,
        max_events=args.max_events,
        max_windows=args.max_windows,
        reset_db=args.reset_db,
    )
    app = create_app(config_path=str(config_path))
    print(f"Smoke server: http://{args.host}:{args.port}")
    print(f"Config: {config_path}")
    print("Replay uses sample mode, an independent smoke database, and a bounded window count.")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Launcher for the Temporal SNA dashboard server.

Why this exists:
    `uvicorn app.api.server:create_app ...` and even `python -m uvicorn ...`
    can fail to find the `api` package because uvicorn's CLI does not
    guarantee that the current working directory is on sys.path.

    Running this file as a script guarantees that the project root is
    sys.path[0], so `import app.api.server` always works.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Force the project root onto sys.path, regardless of how this script
# is invoked. This is safe: it only adds, never removes.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn  # noqa: E402
from app.api.server import create_app  # noqa: E402


def main() -> None:
    app = create_app()
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="info",
    )


if __name__ == "__main__":
    main()
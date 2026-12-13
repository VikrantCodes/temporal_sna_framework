#!/usr/bin/env python3
"""Backward-compatible entry point to the strict v1.3 LM Studio runtime probe."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v13_lmstudio_runtime import main

if __name__ == "__main__":
    raise SystemExit(main())

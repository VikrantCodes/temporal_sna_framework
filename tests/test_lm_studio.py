"""
Standalone LM Studio Diagnostic
===============================
Run this BEFORE the pipeline:

    python -m tests.test_lm_studio

Exit code 0 = LM Studio ready.
Exit code 1 = LM Studio not reachable.
"""

import sys
import yaml

from app.agent.lm_studio_client import LMStudioClient


def main() -> int:
    try:
        with open("app/config/settings.yaml", "r") as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError:
        print("Run this from the project root.")
        return 1

    agent_cfg = cfg.get("agent", {}).get("lm_studio", {})
    client = LMStudioClient(agent_cfg)
    return client.diagnose()


if __name__ == "__main__":
    sys.exit(main())
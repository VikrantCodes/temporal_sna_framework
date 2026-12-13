"""
Reproducibility probe for mitigation targeting.

Runs the same window's mitigation evaluation in two subprocesses and
compares the results. If the outputs differ, the hypothesis is confirmed.

Does NOT modify any source file. Read-only w.r.t. the frozen artifacts.
"""

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


PROBE_SCRIPT = r'''
import json, sys
from app.pipeline import Pipeline

# Load the standard config
from app.api.server import _load_config
cfg = _load_config("app/config/settings.yaml")

# Fix the random seed inside this process so the *only* remaining source
# of variation is the target-selection code we are testing.
import random
random.seed(42)
import numpy as np
np.random.seed(42)

pipeline = Pipeline(cfg, persist=False)

# Take the first N windows and record mitigation results for window 116.
target_window = 116
captured = None
for i, result in enumerate(pipeline.run(max_windows=target_window + 2)):
    if result.window_id == target_window:
        captured = {
            "baseline_score":        result.mitigation.baseline_score,
            "counterfactual_score":  result.mitigation.counterfactual_score,
            "reduction":             result.mitigation.reduction,
            "reduction_pct":         result.mitigation.reduction_pct,
            "intervention_cost":     result.mitigation.intervention_cost,
            "mitigation_score":      result.mitigation.mitigation_score,
            "accepted":              result.mitigation.accepted,
            "action":                result.mitigation.action,
            "modifications":         result.mitigation.modifications,
            "tried_actions":         [
                {"action": t.get("action"),
                 "reduction": t.get("reduction"),
                 "accepted": t.get("accepted")}
                for t in result.mitigation.tried_actions
            ],
        }
        break

print(json.dumps(captured, default=str))
'''


def run_probe():
    """Run the probe script in a fresh subprocess and capture the result."""
    env = {"PYTHONPATH": str(PROJECT_ROOT)}
    r = subprocess.run(
        [sys.executable, "-c", PROBE_SCRIPT],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if r.returncode != 0:
        return {"error": r.stderr.strip()[-2000:]}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"error": f"parse failed: {e}; stdout tail={r.stdout[-500:]}"}


def main():
    a = run_probe()
    b = run_probe()

    keys = [
        "baseline_score", "counterfactual_score", "reduction",
        "reduction_pct", "intervention_cost", "mitigation_score",
        "accepted", "action", "modifications", "tried_actions",
    ]

    print("=" * 80)
    print("PROCESS A:", json.dumps(a, indent=2)[:1500])
    print("=" * 80)
    print("PROCESS B:", json.dumps(b, indent=2)[:1500])
    print("=" * 80)

    diffs = []
    for k in keys:
        if a.get(k) != b.get(k):
            diffs.append(k)

    if not diffs:
        print("RESULT: IDENTICAL — no nondeterminism detected on this window.")
    else:
        print(f"RESULT: DIFFERENT — fields that differ: {diffs}")
        print("This confirms the reproducibility issue.")


if __name__ == "__main__":
    main()
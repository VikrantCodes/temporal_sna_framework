import json
from pathlib import Path
import subprocess
import sys


def test_completion_audit_is_explicit_about_data_gates_and_never_runs_holdout(tmp_path):
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "audit"
    proc = subprocess.run(
        [sys.executable, "scripts/run_framework_completion_audit.py", "--project-root", str(root), "--output-dir", str(output)],
        cwd=root, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads((output / "framework_completion_audit.json").read_text())
    assert report["confirmatory_holdout_launched"] is False
    assert report["frozen_baseline"]["verified"] == 61
    assert report["scientific_gates"]["final_confirmatory_holdout"]["status"] == "NOT_RUN_BY_DESIGN"
    assert report["scientific_gates"]["risk_calibration"]["status"] == "BLOCKED_DATA"

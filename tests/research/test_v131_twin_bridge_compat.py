from __future__ import annotations
import json
from pathlib import Path

from app.research.topology_twin_runtime_bridge import (
    classify_skill_gate,
    wrap_run_topology_digital_twin,
)


def _report():
    return {
        "status": "COMPLETE_REVIEW_REQUIRED",
        "n_windows": 50,
        "forecast_selection": {
            "selected_model": "persistence",
            "moving_block_bootstrap_skill_ci": {
                "status": "complete_descriptive", "n_windows": 10,
                "n_bootstrap": 2000, "skill": 0.01,
                "ci_low": -0.1, "ci_high": 0.1,
                "confirmatory_unseen_holdout_attested": False,
            },
        },
    }


def test_legacy_signature_does_not_crash_on_new_cli_kwargs(tmp_path):
    captured = {}
    def legacy(events, output_dir, *, window_seconds=3600, lookback=4):
        captured.update(window_seconds=window_seconds, lookback=lookback)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        return _report()

    wrapped = wrap_run_topology_digital_twin(legacy)
    result = wrapped([], tmp_path, window_seconds=1800, lookback=5,
                     bootstrap_samples=2000, confirmatory_unseen_holdout=True)

    assert captured == {"window_seconds": 1800, "lookback": 5}
    assert result["skill_gate_status"] == "INCONCLUSIVE_HELDOUT_SKILL"
    assert result["confirmatory_gate_pass"] is False
    compat = result["runtime_compatibility"]
    assert "bootstrap_samples" in compat["unsupported_kwargs"]
    assert compat["bootstrap_finite_resamples_reported"] == 2000
    assert "confirmatory_unseen_holdout" in compat["unsupported_kwargs"]
    saved = json.loads((tmp_path / "topology_twin_report.json").read_text())
    assert saved["runtime_compatibility"]["compatibility_warning"] is True
    assert (tmp_path / "topology_twin_gate.json").is_file()


def test_supported_bootstrap_alias_is_forwarded(tmp_path):
    captured = {}
    def alias_run(events, output_dir, *, n_bootstrap=123, confirmatory_holdout=False):
        captured.update(n_bootstrap=n_bootstrap, confirmatory_holdout=confirmatory_holdout)
        return _report()
    wrapped = wrap_run_topology_digital_twin(alias_run)
    wrapped([], tmp_path, bootstrap_samples=700, confirmatory_unseen_holdout=True)
    assert captured == {"n_bootstrap": 700, "confirmatory_holdout": True}


def test_skill_gate_requires_point_estimate_ci_and_enough_windows():
    # A positive CI without the observed point estimate must not pass.
    assert classify_skill_gate({"ci_low": 0.01, "ci_high": 0.2, "n_windows": 20})["status"] == "INCONCLUSIVE_HELDOUT_SKILL"

    # Passing requires the point RMSE skill and the full confidence interval above zero.
    passed = classify_skill_gate({"skill": 0.1, "ci_low": 0.01, "ci_high": 0.2, "n_windows": 20})
    assert passed["status"] == "PASS_HELDOUT_SKILL_WITH_CI"
    assert passed["skill_vs_persistence"] == 0.1

    assert classify_skill_gate({"skill": 0.1, "ci_low": 0.01, "ci_high": 0.2, "n_windows": 2})["status"] == "INCONCLUSIVE_HELDOUT_SKILL"
    assert classify_skill_gate({"skill": 0.1, "ci_low": None, "ci_high": 0.2, "n_windows": 20})["status"] == "INCONCLUSIVE_HELDOUT_SKILL"
    assert classify_skill_gate({"skill": -0.1, "ci_low": 0.01, "ci_high": 0.2, "n_windows": 20})["status"] == "INCONCLUSIVE_HELDOUT_SKILL"
    assert classify_skill_gate({"skill": -0.1, "ci_low": -0.2, "ci_high": -0.01, "n_windows": 20})["status"] == "FAIL_HELDOUT_SKILL_WITH_CI"


def test_actual_topology_twin_writes_report_and_gate_on_synthetic_events(tmp_path):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from app.research.topology_digital_twin import run_topology_digital_twin

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    events = []
    for window in range(80):
        for j in range(4):
            source = f"n{(window + j) % 47}"
            target = f"n{(window + j + 1 + (window % 5)) % 53}"
            if source == target:
                target = f"x{window}_{j}"
            events.append(SimpleNamespace(
                timestamp=start + timedelta(seconds=60 * window + j),
                source_node=source, target_node=target, weight=1.0,
            ))

    report = run_topology_digital_twin(
        events, tmp_path, window_seconds=60, lookback=4, bootstrap_samples=100,
        confirmatory_unseen_holdout=False,
    )
    assert report["status"] == "COMPLETE_REVIEW_REQUIRED"
    assert (tmp_path / "topology_state_windows.csv").is_file()
    assert (tmp_path / "topology_forecast_detail.csv").is_file()
    assert (tmp_path / "topology_twin_report.json").is_file()
    assert (tmp_path / "topology_twin_gate.json").is_file()
    gate = json.loads((tmp_path / "topology_twin_gate.json").read_text())
    assert gate["status"] in {
        "PASS_HELDOUT_SKILL_WITH_CI",
        "FAIL_HELDOUT_SKILL_WITH_CI",
        "INCONCLUSIVE_HELDOUT_SKILL",
    }
    assert gate["confirmatory_gate_pass"] is False

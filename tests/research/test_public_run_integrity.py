from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.research.public_run_integrity import (
    build_public_scientific_readiness,
    finish_confirmatory_holdout_lock,
    prepare_confirmatory_holdout_lock,
    remap_plan_to_occupied_windows,
    run_suite_with_occupied_window_guard,
)


def _events_with_empty_windows(empty=(18, 19), n_windows=48, window_seconds=3600):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    events = []
    for window in range(n_windows):
        if window in set(empty):
            continue
        events.append(SimpleNamespace(
            timestamp=start + timedelta(seconds=window * window_seconds + 60),
            source_node=f"n{window % 9}", target_node=f"n{(window + 1) % 9}", weight=1.0,
        ))
    return events


def _plan(n_windows=48):
    all_rows = [
        {"partition": "validation", "anomaly_type": "A", "target_window": 18, "effective_duration_windows": 3, "duration_windows": 3, "seed": 101},
        {"partition": "validation", "anomaly_type": "B", "target_window": 24, "effective_duration_windows": 1, "duration_windows": 1, "seed": 102},
        {"partition": "test", "anomaly_type": "A", "target_window": 36, "effective_duration_windows": 3, "duration_windows": 3, "seed": 201},
        {"partition": "test", "anomaly_type": "B", "target_window": 42, "effective_duration_windows": 1, "duration_windows": 1, "seed": 202},
    ]
    return {
        "n_windows": n_windows,
        "guard_windows": 1,
        "max_effective_duration_windows": 3,
        "partition_bounds": {"train": {"start": 0, "end": 14}, "validation": {"start": 15, "end": 29}, "test": {"start": 30, "end": 47}},
        "min_injection_separation_windows_by_partition": {"validation": 4, "test": 4},
        "all_injections": all_rows,
        "validation": [r.copy() for r in all_rows if r["partition"] == "validation"],
        "test": [r.copy() for r in all_rows if r["partition"] == "test"],
    }


def test_plan_retargets_empty_target_to_populated_full_episode_without_changing_duration():
    plan = remap_plan_to_occupied_windows(_plan(), _events_with_empty_windows(), {"window_minutes": 60})
    assert plan["occupied_window_audit"]["status"] == "PASS"
    assert plan["occupied_window_audit"]["all_episode_source_windows_populated"] is True
    assert plan["occupied_window_audit"]["retargeted_count"] >= 1
    for row in plan["all_injections"]:
        assert row["target_window"] != 18 or row["partition"] != "validation"
        duration = row["effective_duration_windows"]
        assert len(row["source_event_counts_for_episode_windows"]) == duration
        assert min(row["source_event_counts_for_episode_windows"]) > 0
    assert {r["anomaly_type"] for r in plan["validation"]} == {"A", "B"}
    assert {r["anomaly_type"] for r in plan["test"]} == {"A", "B"}
    assert min(plan["actual_min_target_gap_windows_by_partition"]["validation"] for _ in [0]) >= 4


def test_plan_fails_closed_when_no_contiguous_populated_episode_is_available():
    sparse = _events_with_empty_windows(empty=range(12, 48), n_windows=48)
    with pytest.raises(ValueError, match="No valid populated target span|Cannot place all"):
        remap_plan_to_occupied_windows(_plan(), sparse, {"window_minutes": 60})


def test_confirmatory_holdout_lock_is_hash_bound_and_one_shot(tmp_path):
    config_path = tmp_path / "research.yaml"
    config_path.write_text("seed: 42\n", encoding="utf-8")
    config = {
        "models": {"ml.one": {"enabled": True}, "dl.two": {"enabled": True}},
        "benchmark": {"train_fraction": 0.5, "validation_fraction": 0.25},
    }
    lock = prepare_confirmatory_holdout_lock(
        tmp_path / "out", dataset_info={"sha256": "abc", "path": "public.txt.gz", "total": 100, "native_anomaly_labels_available": False},
        config=config, source_files=[config_path], seeds=[1701, 1801], window_minutes=360, speedup=10000,
        n_windows=100, benchmark_mode="on", planned_benchmark_summaries=[{"seed": 1701, "fingerprint": "p1"}],
    )
    assert lock["status"] == "LOCKED_BEFORE_EVALUATION"
    assert lock["planned_benchmark_plan_fingerprint"]
    finished = finish_confirmatory_holdout_lock(lock, suite_root=tmp_path / "out" / "suite_1", completed=True)
    assert finished["status"] == "EVALUATED_DO_NOT_REUSE"
    with pytest.raises(RuntimeError, match="already consumed"):
        prepare_confirmatory_holdout_lock(
            tmp_path / "out", dataset_info={"sha256": "abc", "path": "public.txt.gz", "total": 100},
            config=config, source_files=[config_path], seeds=[1701, 1801], window_minutes=360, speedup=10000,
            n_windows=100, benchmark_mode="on", planned_benchmark_summaries=[{"seed": 1701, "fingerprint": "p1"}],
        )


def test_scientific_readiness_does_not_promote_synthetic_or_simulated_evidence_to_real_world_claims(tmp_path):
    seed = tmp_path / "seed_1701"
    seed.mkdir()
    (seed / "summary.json").write_text(json.dumps({
        "status": "complete",
        "evaluation_protocol": {"test_split_not_used_for_threshold_selection": True},
        "limitations": {"learned_models_fit_on_train_only": True},
    }), encoding="utf-8")
    (seed / "risk_learning.json").write_text(json.dumps({"status": "pending_data", "reason": "independent labels required"}), encoding="utf-8")
    (seed / "mitigation_research.json").write_text(json.dumps({"status": "complete", "enabled": True, "live_graph_mutation": False, "database_write": False}), encoding="utf-8")
    (seed / "agentic_summary.json").write_text(json.dumps({"agent_stats": {"llm_calls": 2, "llm_success": 1, "fallback": 1}, "local_only": True}), encoding="utf-8")
    report = build_public_scientific_readiness(
        tmp_path,
        dataset_info={"name": "SNAP CollegeMsg", "native_anomaly_labels_available": False},
        agent_probe={"enabled": True, "status": "local_model_available"},
        topology_twin_report={"status": "COMPLETE_REVIEW_REQUIRED", "scientific_gate": {"status": "PASS_HELDOUT_SKILL_WITH_CI"}, "forecast_selection": {"selected_model": "ridge", "test_skill_vs_persistence": 0.2, "test_skill_ci_95": [0.05, 0.3]}},
        holdout_lock={"status": "EVALUATED_DO_NOT_REUSE", "lock_id": "lock123"},
    )
    assert report["status"] == "SCIENTIFICALLY_INCOMPLETE_BLOCKED"
    assert report["natural_anomaly_detection"]["status"] == "BLOCKED_NATIVE_ANOMALY_LABELS_UNAVAILABLE"
    assert report["learned_risk"]["status"] == "BLOCKED_INDEPENDENT_RISK_LABELS_REQUIRED"
    assert report["mitigation"]["status"] == "SIMULATION_EVALUATED_NOT_CAUSAL"
    assert report["agentic_inference"]["status"] == "LOCAL_LLM_INFERENCE_OBSERVED"
    assert any("real-world intervention outcomes" in item for item in report["blockers"])


def test_suite_guard_remaps_benchmark_plan_before_injector_receives_it(monkeypatch):
    import app.research.benchmark as benchmark_module

    events = _events_with_empty_windows()
    builder = SimpleNamespace(
        config={"stream": {"window_minutes": 60}},
        load_events=lambda: list(events),
    )
    original_planner = benchmark_module.build_benchmark_plan
    monkeypatch.setattr(benchmark_module, "build_benchmark_plan", lambda config, *, n_windows: _plan(n_windows))

    def fake_benchmark_run(self, actual_builder, max_windows=None):
        actual_builder.load_events()
        return benchmark_module.build_benchmark_plan(self.config, n_windows=48)

    monkeypatch.setattr(benchmark_module.AnomalyBenchmark, "run", fake_benchmark_run)

    class Suite:
        def run(self, *, max_windows, benchmark_mode):
            return benchmark_module.AnomalyBenchmark({"ensure_populated_target_windows": True}).run(builder, max_windows)

    result = run_suite_with_occupied_window_guard(Suite(), max_windows=None, benchmark_mode="on")
    assert result["occupied_window_audit"]["status"] == "PASS"
    assert result["occupied_window_audit"]["all_episode_source_windows_populated"] is True
    assert any(row["retargeted"] for row in result["occupied_window_audit"]["assignments"])
    assert benchmark_module.build_benchmark_plan is not original_planner


def test_agentic_fallback_only_is_explicit_and_does_not_enable_llm_client():
    from app.research.agentic import LocalAgenticEvaluator

    evaluator = LocalAgenticEvaluator({
        "fallback_only": True,
        "allow_fallback_on_llm_error": True,
        "lm_studio": {"enabled": True, "base_url": "http://127.0.0.1:1234", "model": "must-not-be-called"},
    }, object())
    assert evaluator.execution_mode == "deterministic_fallback_only"
    assert evaluator.agent.diagnostic_skip_llm is True
    assert evaluator.agent.llm.enabled is False
    assert evaluator.allow_fallback_on_llm_error is True


def test_fallback_mode_is_not_misreported_as_successful_llm_inference(tmp_path):
    seed = tmp_path / "seed_1701"
    seed.mkdir()
    (seed / "summary.json").write_text(json.dumps({
        "status": "complete",
        "evaluation_protocol": {"test_split_not_used_for_threshold_selection": True},
        "limitations": {"learned_models_fit_on_train_only": True},
    }), encoding="utf-8")
    (seed / "agentic_summary.json").write_text(json.dumps({
        "enabled": True, "execution_mode": "deterministic_fallback_only", "local_only": True,
        "agent_stats": {"llm_calls": 0, "llm_success": 0, "fallback": 12},
    }), encoding="utf-8")
    report = build_public_scientific_readiness(
        tmp_path, dataset_info={"name": "SNAP CollegeMsg", "native_anomaly_labels_available": False},
        agent_probe={"enabled": False, "status": "localhost_lm_studio_unavailable"},
        topology_twin_report={"status": "COMPLETE_REVIEW_REQUIRED", "scientific_gate": {"status": "INCONCLUSIVE_HELDOUT_SKILL"}},
        holdout_lock=None,
    )
    assert report["agentic_inference"]["status"] == "LOCAL_LLM_UNAVAILABLE_OR_DISABLED; DETERMINISTIC_FALLBACK_OBSERVED"
    assert not any("successful local LLM inference is not evidenced" in x for x in report["blockers"])
    assert report["status"] == "SCIENTIFICALLY_INCOMPLETE_BLOCKED"


def test_interrupted_confirmatory_run_with_seed_artifacts_is_marked_consumed(tmp_path):
    config_path = tmp_path / "research.yaml"
    config_path.write_text("seed: 42\n", encoding="utf-8")
    root = tmp_path / "out"
    lock = prepare_confirmatory_holdout_lock(
        root, dataset_info={"sha256": "abc", "total": 100},
        config={"models": {"ml.one": {"enabled": True}}, "benchmark": {"train_fraction": 0.5, "validation_fraction": 0.25}},
        source_files=[config_path], seeds=[73101], window_minutes=360, speedup=10000,
        n_windows=100, benchmark_mode="on", planned_benchmark_summaries=[{"fingerprint": "p1"}],
    )
    partial = root / "suite_partial" / "seed_73101"
    partial.mkdir(parents=True)
    (partial / "training.log").write_text("model started before interruption", encoding="utf-8")
    finished = finish_confirmatory_holdout_lock(
        lock, suite_root=root / "suite_partial", completed=False, error="interrupt",
    )
    assert finished["status"] == "PARTIAL_TEST_EVALUATION_DO_NOT_REUSE"
    with pytest.raises(RuntimeError, match="already consumed"):
        prepare_confirmatory_holdout_lock(
            root, dataset_info={"sha256": "abc", "total": 100},
            config={"models": {"ml.one": {"enabled": True}}, "benchmark": {"train_fraction": 0.5, "validation_fraction": 0.25}},
            source_files=[config_path], seeds=[73101], window_minutes=360, speedup=10000,
            n_windows=100, benchmark_mode="on", planned_benchmark_summaries=[{"fingerprint": "p1"}],
        )

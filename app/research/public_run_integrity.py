"""Integrity helpers for public temporal replay, confirmatory holdouts and science gates.

This module does not invent labels. It fixes sparse-timeline benchmark placement and
emits explicit BLOCKED/FAIL/PASS states for evidence that can/cannot be evaluated.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _to_utc(value: Any) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, (int, float)):
        result = datetime.fromtimestamp(float(value), tz=timezone.utc)
    else:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)


def _event_timestamp(event: Any) -> datetime:
    if isinstance(event, dict):
        raw = event.get("timestamp", event.get("time", event.get("ts")))
    else:
        raw = getattr(event, "timestamp", None)
    if raw is None:
        raise ValueError("Every public replay event needs a timestamp")
    return _to_utc(raw)


def _occupied_counts(events: list[Any], stream_cfg: dict[str, Any], n_windows: int) -> tuple[list[int], int, int]:
    if not events:
        raise ValueError("Cannot plan injected anomalies: public event stream is empty")
    window_seconds = int(stream_cfg.get("window_minutes", 60)) * 60
    if window_seconds <= 0:
        raise ValueError("stream.window_minutes must be positive")
    times = [_event_timestamp(event) for event in events]
    start_filter = stream_cfg.get("start_time")
    end_filter = stream_cfg.get("end_time")
    start_dt = _to_utc(start_filter) if start_filter else None
    end_dt = _to_utc(end_filter) if end_filter else None
    eligible_times = [
        timestamp for timestamp in times
        if (start_dt is None or timestamp >= start_dt)
        and (end_dt is None or timestamp <= end_dt)
    ]
    if not eligible_times:
        raise ValueError("No eligible source events remain after stream start_time/end_time filters")
    # ReplayEngine starts at align(max(first event timestamp, configured start_time)).
    replay_first = min(times)
    if start_dt is not None and start_dt > replay_first:
        replay_first = start_dt
    anchor_epoch = math.floor(replay_first.timestamp() / window_seconds) * window_seconds
    counts = [0] * int(n_windows)
    for timestamp in eligible_times:
        index = int((timestamp.timestamp() - anchor_epoch) // window_seconds)
        if 0 <= index < len(counts):
            counts[index] += 1
    return counts, window_seconds, int(anchor_epoch)


def remap_plan_to_occupied_windows(
    plan: dict[str, Any],
    events: list[Any],
    stream_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Retarget planned injections to populated source windows without changing splits.

    Every source window used by an injected episode must contain at least one original
    event. This is especially important for TEMPORAL_DRIFT, whose configured ramp plus
    persistence span covers several consecutive windows. Retargeting is deterministic,
    preserves validation/test partitions and enforces the protocol's minimum separation.
    It fails closed rather than dropping families or shortening episodes silently.
    """
    n_windows = int(plan.get("n_windows", 0))
    if n_windows < 1:
        raise ValueError("Benchmark plan has no windows")
    occupancy, window_seconds, anchor_epoch = _occupied_counts(events, stream_cfg, n_windows)
    partitions = ("validation", "test")
    bounds = plan.get("partition_bounds", {}) or {}
    guard = int(plan.get("guard_windows", 0))
    max_duration = int(plan.get("max_effective_duration_windows", 1))
    separation_map = plan.get("min_injection_separation_windows_by_partition", {}) or {}
    original_records = [dict(row) for row in (plan.get("all_injections", []) or [])]
    if not original_records:
        return {**plan, "occupied_window_audit": {
            "status": "NOT_APPLICABLE", "reason": "no injections in plan",
            "occupied_window_count": sum(v > 0 for v in occupancy),
            "total_window_count": len(occupancy),
        }}

    updates: dict[tuple[str, str, int], dict[str, Any]] = {}
    assignment_audit: list[dict[str, Any]] = []
    for partition in partitions:
        partition_rows = sorted(
            [row for row in original_records if str(row.get("partition")) == partition],
            key=lambda row: (int(row["target_window"]), str(row.get("anomaly_type")), int(row.get("seed", 0))),
        )
        if not partition_rows:
            continue
        boundary = bounds.get(partition)
        if not isinstance(boundary, dict):
            raise ValueError(f"Benchmark plan is missing {partition} partition bounds")
        start, end = int(boundary["start"]), int(boundary["end"])
        lower = start + guard
        upper = end - guard - max_duration + 1
        if upper < lower:
            raise ValueError(f"{partition} partition is too short after applying configured temporal guard")
        min_separation = max(1, int(separation_map.get(partition, plan.get("min_injection_separation_windows", 1))))
        candidates_by_row: list[list[int]] = []
        for row in partition_rows:
            old_target = int(row["target_window"])
            duration = max(1, int(row.get("effective_duration_windows", row.get("duration_windows", 1))))
            high = min(upper, end - guard - duration + 1)
            candidates = [
                target for target in range(lower, high + 1)
                if all(occupancy[idx] > 0 for idx in range(target, target + duration))
            ]
            candidates.sort(key=lambda target: (abs(target - old_target), target))
            if not candidates:
                occupied_total = sum(occupancy[lower:high + duration])
                raise ValueError(
                    f"No valid populated target span for {row.get('anomaly_type')} in {partition}: "
                    f"duration={duration} windows, allowed=[{lower},{high}], "
                    f"occupied_windows={sum(v > 0 for v in occupancy[lower:high + duration])}. "
                    "Use a coarser event-time window or reduce the configured episode span explicitly; "
                    "the benchmark will not silently alter the anomaly definition."
                )
            candidates_by_row.append(candidates)

        assigned: list[int] = []

        def search(index: int, previous: int | None) -> bool:
            if index >= len(partition_rows):
                return True
            old_target = int(partition_rows[index]["target_window"])
            remaining = len(partition_rows) - index - 1
            for candidate in candidates_by_row[index]:
                if previous is not None and candidate - previous < min_separation:
                    continue
                if candidate > upper - remaining * min_separation:
                    continue
                assigned.append(candidate)
                if search(index + 1, candidate):
                    return True
                assigned.pop()
            return False

        if not search(0, None):
            counts_detail = {str(row.get("anomaly_type")): len(cands) for row, cands in zip(partition_rows, candidates_by_row)}
            raise ValueError(
                f"Cannot place all {partition} injections in populated source windows while preserving "
                f"minimum separation={min_separation}; candidates by family={counts_detail}. "
                "The run was stopped before model fitting rather than weakening the pairing protocol."
            )

        for row, target, candidates in zip(partition_rows, assigned, candidates_by_row):
            old_target = int(row["target_window"])
            duration = max(1, int(row.get("effective_duration_windows", row.get("duration_windows", 1))))
            event_counts = [int(occupancy[idx]) for idx in range(target, target + duration)]
            update = dict(row)
            update["requested_target_window"] = old_target
            update["target_window"] = int(target)
            update["occupied_window_retargeted"] = bool(target != old_target)
            update["source_event_counts_for_episode_windows"] = event_counts
            update["available_occupied_candidate_count"] = int(len(candidates))
            key = (partition, str(row.get("anomaly_type")), int(row.get("seed", 0)))
            updates[key] = update
            assignment_audit.append({
                "partition": partition,
                "anomaly_type": str(row.get("anomaly_type")),
                "seed": int(row.get("seed", 0)),
                "requested_target_window": old_target,
                "assigned_target_window": int(target),
                "retargeted": bool(target != old_target),
                "effective_duration_windows": duration,
                "source_event_counts_for_episode_windows": event_counts,
                "available_occupied_candidate_count": int(len(candidates)),
            })

    def replace_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result = []
        for row in rows:
            key = (str(row.get("partition")), str(row.get("anomaly_type")), int(row.get("seed", 0)))
            result.append(dict(updates.get(key, row)))
        return result

    updated = dict(plan)
    updated["validation"] = replace_rows(list(plan.get("validation", []) or []))
    updated["test"] = replace_rows(list(plan.get("test", []) or []))
    updated["all_injections"] = replace_rows(original_records)
    updated["actual_min_target_gap_windows_by_partition"] = {}
    for partition in partitions:
        targets = sorted(int(row["target_window"]) for row in updated["all_injections"] if row.get("partition") == partition)
        updated["actual_min_target_gap_windows_by_partition"][partition] = min(
            (b - a for a, b in zip(targets, targets[1:])), default=0
        )
    updated["target_placement_mode"] = str(plan.get("target_placement_mode", "unknown")) + "+occupied_window_constrained"
    updated["occupied_window_audit"] = {
        "status": "PASS",
        "window_seconds": int(window_seconds),
        "anchor_epoch_seconds": int(anchor_epoch),
        "total_window_count": int(n_windows),
        "occupied_window_count": int(sum(v > 0 for v in occupancy)),
        "empty_window_count": int(sum(v == 0 for v in occupancy)),
        "planned_injection_count": int(len(assignment_audit)),
        "retargeted_count": int(sum(row["retargeted"] for row in assignment_audit)),
        "all_episode_source_windows_populated": bool(all(all(n > 0 for n in row["source_event_counts_for_episode_windows"]) for row in assignment_audit)),
        "min_injection_separation_windows_by_partition": {k: int(v) for k, v in separation_map.items()},
        "assignments": assignment_audit,
        "interpretation": "Targets were shifted only within their existing chronological partition to windows with original source events. Episode durations, family roster, seeds, labels and minimum separation were retained.",
    }
    return updated


def run_suite_with_occupied_window_guard(suite, *, max_windows: int | None, benchmark_mode: str) -> dict[str, Any]:
    """Install an in-process guard for this public-dataset run only.

    Hooks the already imported AnomalyBenchmark planner, captures its clean source events,
    and retargets the plan before specs are constructed. Restores the original method and
    functions even if the run raises. Other research runs and the frozen baseline are untouched.
    """
    import app.research.benchmark as benchmark_module

    benchmark_class = benchmark_module.AnomalyBenchmark
    original_run = benchmark_class.run
    original_planner = benchmark_module.build_benchmark_plan

    def guarded_run(self, builder, max_windows_arg=None):
        capture: dict[str, list[Any]] = {}
        original_load = builder.load_events

        def capture_load_events():
            loaded = original_load()
            capture["events"] = list(loaded)
            return loaded

        builder.load_events = capture_load_events

        def guarded_planner(config, *, n_windows):
            plan = original_planner(config, n_windows=n_windows)
            if not bool((config or {}).get("ensure_populated_target_windows", False)):
                return plan
            if not capture.get("events"):
                raise RuntimeError("Occupied-window benchmark guard could not capture clean source events")
            return remap_plan_to_occupied_windows(
                plan, capture["events"], builder.config.get("stream", {}) or {}
            )

        benchmark_module.build_benchmark_plan = guarded_planner
        try:
            return original_run(self, builder, max_windows_arg)
        finally:
            benchmark_module.build_benchmark_plan = original_planner
            builder.load_events = original_load

    benchmark_class.run = guarded_run
    try:
        return suite.run(max_windows=max_windows, benchmark_mode=benchmark_mode)
    finally:
        benchmark_class.run = original_run
        benchmark_module.build_benchmark_plan = original_planner


def _model_names(config: dict[str, Any]) -> list[str]:
    return sorted(
        str(name) for name, value in (config.get("models", {}) or {}).items()
        if isinstance(value, dict) and value.get("enabled", True)
    )


def prepare_confirmatory_holdout_lock(
    output_root: Path,
    *,
    dataset_info: dict[str, Any],
    config: dict[str, Any],
    source_files: list[Path],
    seeds: list[int],
    window_minutes: int,
    speedup: float,
    n_windows: int,
    benchmark_mode: str,
    planned_benchmark_summaries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write a hash-bound one-shot holdout protocol before evaluation begins."""
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / "confirmatory_holdout_lock.json"
    train_fraction = float((config.get("benchmark", {}) or {}).get("train_fraction", 0.60))
    validation_fraction = float((config.get("benchmark", {}) or {}).get("validation_fraction", 0.20))
    n_train = int(int(n_windows) * train_fraction)
    n_val = int(int(n_windows) * validation_fraction)
    test_start = n_train + n_val
    test_end = int(n_windows) - 1
    if n_train < 1 or n_val < 1 or test_start > test_end:
        raise ValueError("Confirmatory holdout requires non-empty chronological train, validation and test partitions")
    files = []
    for path in source_files:
        if path.is_file():
            files.append({"path": str(path.resolve()), "sha256": _sha256(path)})
    payload = {
        "schema_version": "public_temporal_confirmatory_holdout_lock_v1",
        "dataset_sha256": dataset_info.get("sha256"),
        "dataset_url": dataset_info.get("url"),
        "dataset_path": dataset_info.get("path"),
        "dataset_rows": dataset_info.get("total"),
        "source_config_files": files,
        "runtime_config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")).hexdigest(),
        "seeds": [int(seed) for seed in seeds],
        "window_minutes": int(window_minutes),
        "replay_speedup": float(speedup),
        "benchmark_mode": str(benchmark_mode),
        "enabled_model_roster": _model_names(config),
        "planned_benchmark_runs": planned_benchmark_summaries or [],
        "planned_benchmark_plan_fingerprint": hashlib.sha256(
            json.dumps(planned_benchmark_summaries or [], sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "chronological_split": {
            "train": [0, max(-1, n_train - 1)],
            "validation": [n_train, max(n_train - 1, test_start - 1)],
            "test_final_tail": [test_start, test_end],
            "train_fraction": train_fraction,
            "validation_fraction": validation_fraction,
            "test_fraction": max(0.0, 1.0 - train_fraction - validation_fraction),
        },
        "threshold_source": "validation_only; code audit requires no test labels for threshold selection",
        "native_anomaly_labels": False,
        "evaluation_target": "synthetic injected anomaly detection on a public historical temporal stream",
        "status": "LOCKED_BEFORE_EVALUATION",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "rules": [
            "Do not tune models, thresholds, features, anomaly injection definitions or policies after opening test results.",
            "The lock is one-shot for this exact dataset/config/model/seeds signature.",
            "Test results support synthetic-anomaly evaluation only; CollegeMsg has no native anomaly labels for this task.",
        ],
    }
    signature_fields = {k: payload[k] for k in (
        "dataset_sha256", "source_config_files", "runtime_config_sha256", "seeds",
        "window_minutes", "replay_speedup", "benchmark_mode", "enabled_model_roster",
        "planned_benchmark_plan_fingerprint", "chronological_split",
    )}
    payload["lock_id"] = hashlib.sha256(json.dumps(signature_fields, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")).hexdigest()

    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing.get("lock_id") != payload["lock_id"]:
            raise RuntimeError(
                f"Confirmatory output root already has a different holdout lock: {lock_path}. "
                "Use a new output root and genuinely unused target period/data; do not overwrite an earlier holdout."
            )
        if existing.get("status") in {"EVALUATED_DO_NOT_REUSE", "PARTIAL_TEST_EVALUATION_DO_NOT_REUSE"}:
            raise RuntimeError(
                f"This confirmatory holdout was already consumed: {lock_path}. Do not re-run or tune against it."
            )
        payload["resumed_from_existing_incomplete_lock"] = True
    _write_lock(lock_path, payload)
    return {"path": str(lock_path), **payload}


def _write_lock(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def finish_confirmatory_holdout_lock(lock_info: dict[str, Any] | None, *, suite_root: Path | None, completed: bool, error: str | None = None) -> dict[str, Any] | None:
    if not lock_info:
        return None
    path = Path(str(lock_info["path"]))
    payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(lock_info)
    payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["suite_root"] = str(suite_root.resolve()) if suite_root else None
    if completed:
        payload["status"] = "EVALUATED_DO_NOT_REUSE"
        payload["test_results_consumed"] = True
    else:
        payload["error"] = error
        # Conservatively treat any seed-level artifact as consuming the holdout.
        # If a run was interrupted and we cannot prove no test scores were seen, it
        # must not be rerun on the same lock/root as though the holdout were untouched.
        root = path.parent
        evaluated = any(
            p.is_file() and any(part.startswith("seed_") for part in p.parts)
            for p in root.glob("suite_*/seed_*/**/*")
        )
        payload["status"] = "PARTIAL_TEST_EVALUATION_DO_NOT_REUSE" if evaluated else "RETRYABLE_FAILURE_BEFORE_TEST_EVALUATION"
        payload["test_results_consumed"] = bool(evaluated)
    _write_lock(path, payload)
    return {"path": str(path), **payload}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _phase_files(suite_root: Path, filename: str) -> list[Path]:
    return sorted(suite_root.glob(f"seed_*/**/{filename}"))


def build_public_scientific_readiness(
    suite_root: Path,
    *,
    dataset_info: dict[str, Any],
    agent_probe: dict[str, Any],
    topology_twin_report: dict[str, Any],
    holdout_lock: dict[str, Any] | None,
    run_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Consolidate hard evidence gates without promoting blocked claims to success."""
    suite_root = suite_root.resolve()
    summary_files = sorted(suite_root.glob("seed_*/summary.json"))
    execution_audits = []
    for path in summary_files:
        summary = _read_json(path) or {}
        protocol = summary.get("evaluation_protocol", {}) or {}
        execution_audits.append({
            "seed_run": path.parent.name,
            "execution_status": summary.get("status"),
            "test_split_not_used_for_threshold_selection": protocol.get("test_split_not_used_for_threshold_selection"),
            "fit_audit": summary.get("limitations", {}).get("learned_models_fit_on_train_only"),
        })
    expected_seed_count = None
    if isinstance(holdout_lock, dict) and isinstance(holdout_lock.get("seeds"), list):
        expected_seed_count = len(holdout_lock["seeds"])
    protocol_pass = (
        bool(execution_audits)
        and all(
            row.get("execution_status") == "complete"
            and row.get("test_split_not_used_for_threshold_selection") is True
            and row.get("fit_audit") is True
            for row in execution_audits
        )
        and (expected_seed_count is None or len(execution_audits) == expected_seed_count)
    )

    risk_paths = _phase_files(suite_root, "risk_learning.json")
    risk_rows = []
    for path in risk_paths:
        payload = _read_json(path) or {}
        risk_rows.append({"seed_run": next((p.name for p in path.parents if p.name.startswith("seed_")), path.parent.name), "status": payload.get("status"), "reason": payload.get("reason"), "label_source": payload.get("label_source"), "independent_labels_declared": payload.get("independent_labels_declared")})
    risk_has_independent = any(row.get("status") == "complete" and row.get("independent_labels_declared") is True and row.get("label_source") for row in risk_rows)
    risk_status = "INDEPENDENT_RISK_LABEL_EVALUATION_AVAILABLE_REVIEW_REQUIRED" if risk_has_independent else "BLOCKED_INDEPENDENT_RISK_LABELS_REQUIRED"

    mitigation_paths = _phase_files(suite_root, "mitigation_research.json")
    mitigation_rows = []
    for path in mitigation_paths:
        payload = _read_json(path) or {}
        mitigation_rows.append({"seed_run": next((p.name for p in path.parents if p.name.startswith("seed_")), path.parent.name), "status": payload.get("status"), "enabled": payload.get("enabled"), "output_rows": payload.get("output_rows"), "live_graph_mutation": payload.get("live_graph_mutation"), "database_write": payload.get("database_write")})
    mitigation_ran = bool(mitigation_rows) and any(row.get("status") == "complete" for row in mitigation_rows)
    mitigation_status = "SIMULATION_EVALUATED_NOT_CAUSAL" if mitigation_ran else "NOT_EVALUATED_OR_PENDING_DATA"

    agent_paths = _phase_files(suite_root, "agentic_summary.json")
    agent_seed_rows = []
    total_calls = total_success = total_fallback = 0
    for path in agent_paths:
        payload = _read_json(path) or {}
        stats = payload.get("agent_stats", {}) or {}
        calls = int(stats.get("llm_calls", 0) or 0)
        success = int(stats.get("llm_success", 0) or 0)
        fallback = int(stats.get("fallback", 0) or 0)
        total_calls += calls; total_success += success; total_fallback += fallback
        seed = next((p.name for p in path.parents if p.name.startswith("seed_")), path.parent.name)
        agent_seed_rows.append({"seed_run": seed, "phase_status": payload.get("status", "summary_written"), "llm_calls": calls, "llm_success": success, "fallback_calls": fallback, "local_only": payload.get("local_only")})
    if total_calls > 0 and total_success > 0:
        agent_status = "LOCAL_LLM_INFERENCE_OBSERVED"
    elif agent_probe.get("enabled") and total_calls == 0:
        agent_status = "LOCAL_MODEL_AVAILABLE_BUT_INFERENCE_NOT_CONFIRMED"
    elif total_calls > 0:
        agent_status = "LOCAL_LLM_CALLS_OBSERVED_NO_SUCCESSFUL_ACTION"
    elif total_fallback > 0:
        agent_status = "LOCAL_LLM_UNAVAILABLE_OR_DISABLED; DETERMINISTIC_FALLBACK_OBSERVED"
    elif agent_probe.get("status") == "disabled_by_request":
        agent_status = "AGENT_DISABLED_BY_REQUEST_NO_INFERENCE"
    else:
        agent_status = "LOCAL_LLM_UNAVAILABLE_OR_DISABLED; NO_INFERENCE_CONFIRMED"

    twin_status = str(topology_twin_report.get("scientific_gate", {}).get("status", topology_twin_report.get("status", "NOT_RUN")))
    lock_status = (holdout_lock or {}).get("status", "NOT_LOCKED")
    if lock_status == "EVALUATED_DO_NOT_REUSE":
        holdout_status = "CONFIRMATORY_HOLDOUT_EVALUATED_ONE_SHOT"
    elif lock_status == "PARTIAL_TEST_EVALUATION_DO_NOT_REUSE":
        holdout_status = "PARTIAL_HOLDOUT_CONSUMED_DO_NOT_REUSE"
    else:
        holdout_status = "NOT_A_LOCKED_CONFIRMATORY_HOLDOUT"

    dataset_label_status = "BLOCKED_NATIVE_ANOMALY_LABELS_UNAVAILABLE" if not dataset_info.get("native_anomaly_labels_available", False) else "NATIVE_LABELS_PRESENT_REQUIRES_PROVENANCE_AUDIT"
    blocks = []
    if dataset_label_status.startswith("BLOCKED"):
        blocks.append("independent natural-anomaly labels are not provided by this dataset")
    if risk_status.startswith("BLOCKED"):
        blocks.append("independent risk/impact labels have not been supplied")
    if mitigation_status != "SIMULATION_EVALUATED_NOT_CAUSAL":
        blocks.append("mitigation outcome experiment did not complete")
    else:
        blocks.append("real-world intervention outcomes are unavailable; simulation is not causal evidence")
    if twin_status != "PASS_HELDOUT_SKILL" and twin_status != "PASS_HELDOUT_SKILL_WITH_CI":
        blocks.append("AI Twin has not passed the held-out persistence-baseline skill gate")
    if holdout_status != "CONFIRMATORY_HOLDOUT_EVALUATED_ONE_SHOT":
        blocks.append("a one-shot confirmatory holdout has not been completed")
    fallback_is_explicit = (
        "DETERMINISTIC_FALLBACK_OBSERVED" in agent_status
        or agent_status == "AGENT_DISABLED_BY_REQUEST_NO_INFERENCE"
    )
    if agent_status != "LOCAL_LLM_INFERENCE_OBSERVED" and not fallback_is_explicit:
        blocks.append("successful local LLM inference is not evidenced; deterministic fallback remains the valid mode")
    if not protocol_pass:
        blocks.append("test-split threshold-isolation audit is absent or did not pass")

    status = "SCIENTIFICALLY_INCOMPLETE_BLOCKED" if blocks else "READY_FOR_INDEPENDENT_SCIENTIFIC_REVIEW"
    return {
        "schema_version": "public_dataset_scientific_readiness_v1",
        "suite_root": str(suite_root),
        "status": status,
        "execution": {
            "seed_summaries": len(summary_files),
            "expected_seed_count_from_confirmatory_lock": expected_seed_count,
            "all_seed_execution_and_fit_threshold_gates_passed": protocol_pass,
            "per_seed_protocol_audits": execution_audits,
            "validation_only_threshold_protocol_passed": protocol_pass,
        },
        "detector_label_provenance": {
            "dataset": dataset_info.get("name", "SNAP CollegeMsg"),
            "native_anomaly_labels_available": bool(dataset_info.get("native_anomaly_labels_available", False)),
            "evaluation_labels": "synthetic controlled-injection labels only",
            "status": dataset_label_status,
            "claim_boundary": "Results do not establish detection of naturally occurring social-network abuse or anomalies.",
        },
        "topology_ai_twin": {
            "status": twin_status,
            "selected_model": (topology_twin_report.get("forecast_selection") or {}).get("selected_model"),
            "test_skill_vs_persistence": (topology_twin_report.get("forecast_selection") or {}).get("test_skill_vs_persistence"),
            "skill_confidence_interval_95": (topology_twin_report.get("forecast_selection") or {}).get("test_skill_ci_95"),
            "causal_intervention_effects_validated": False,
        },
        "mitigation": {"status": mitigation_status, "phase_outputs": mitigation_rows, "real_world_outcome_validation": "BLOCKED_OUTCOME_LABELS_REQUIRED", "live_platform_actions_performed": False},
        "learned_risk": {"status": risk_status, "phase_outputs": risk_rows, "independent_labels_required": True},
        "natural_anomaly_detection": {"status": dataset_label_status, "required_next_evidence": "A public/native anomaly-label dataset or independent expert annotations with provenance; do not relabel injected positives as natural anomalies."},
        "confirmatory_holdout": {"status": holdout_status, "lock_id": (holdout_lock or {}).get("lock_id"), "test_split_not_used_for_threshold_selection": protocol_pass, "test_split_reuse_prohibited_after_completion": True},
        "agentic_inference": {"status": agent_status, "probe_at_start": agent_probe, "total_llm_calls": total_calls, "total_successful_llm_actions": total_success, "total_fallback_calls": total_fallback, "per_seed": agent_seed_rows, "external_llm_calls": False},
        "blockers": blocks,
        "interpretation": "Source-code presence, a completed execution contract, or a passing unit test is not proof of scientific validity. This audit keeps missing independent evidence explicitly blocked.",
    }

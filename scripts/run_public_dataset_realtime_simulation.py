#!/usr/bin/env python3
"""Run the Temporal SNA research stack on a public temporal dataset in accelerated real-time replay.

Default source: SNAP CollegeMsg (public historical interaction events; no social-platform API).
The original event timestamps are retained for window construction. Only wall-clock replay
waits are accelerated, and emitted telemetry measures whether feature computation kept up.
Synthetic anomaly labels are created only by the configured controlled benchmark injector;
the source dataset itself is not claimed to contain native anomaly labels.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
import os
import sys
import time as real_time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SNAP_COLLEGEMSG_URL = "https://snap.stanford.edu/data/CollegeMsg.txt.gz"
DATASET_RELATIVE_PATH = Path("data/public/CollegeMsg.txt.gz")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def fetch_public_dataset(path: Path, *, offline: bool = False, timeout: int = 60) -> dict[str, Any]:
    """Download the official SNAP artifact only when the cache is absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    source = urlparse(SNAP_COLLEGEMSG_URL)
    if source.scheme != "https" or source.hostname != "snap.stanford.edu":
        raise RuntimeError("The configured public dataset source is not the approved HTTPS SNAP host")
    if path.is_file() and path.stat().st_size > 0:
        return {"status": "cache_hit", "path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path), "url": SNAP_COLLEGEMSG_URL}
    if offline:
        raise FileNotFoundError(f"Offline mode requested but dataset cache is missing: {path}")

    part = path.with_suffix(path.suffix + ".download")
    request = urllib.request.Request(
        SNAP_COLLEGEMSG_URL,
        headers={"User-Agent": "TemporalSNA-PublicDatasetResearch/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as output:
            if getattr(response, "status", 200) != 200:
                raise RuntimeError(f"SNAP download returned HTTP {response.status}")
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        # Validate gzip and at least one parseable data row before promoting.
        data_rows = 0
        with gzip.open(part, "rt", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                pieces = line.strip().split()
                if len(pieces) == 3:
                    try:
                        int(pieces[2])
                    except ValueError:
                        continue
                    data_rows += 1
                    break
        if data_rows == 0:
            raise ValueError("Downloaded file is not a valid SNAP CollegeMsg triple stream")
        part.replace(path)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    return {"status": "downloaded", "path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path), "url": SNAP_COLLEGEMSG_URL}


class AcceleratedReplayClock:
    """A module-local clock that makes replay sleep S/speedup while virtual time advances S.

    This object is assigned only to app.streaming.replay_engine.time; the Python process-wide
    time module and unrelated model/training timers are not modified.
    """

    def __init__(self, speedup: float):
        if not math.isfinite(speedup) or speedup <= 0:
            raise ValueError("speedup must be finite and greater than zero")
        self.speedup = float(speedup)
        self._origin = real_time.monotonic()

    def time(self) -> float:
        return (real_time.monotonic() - self._origin) * self.speedup

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            real_time.sleep(float(seconds) / self.speedup)


REPLAY_TELEMETRY: list[dict[str, Any]] = []


def install_accelerated_replay(speedup: float) -> None:
    """Patch only the replay module's clock and builder class for this process."""
    import app.ingestion
    import app.ingestion.college_msg_adapter
    import app.research.orchestrator as orchestrator_module
    import app.research.representation as representation_module
    import app.streaming.replay_engine as replay_module
    from app.ingestion.college_msg_adapter import CollegeMsgTemporalAdapter

    app.ingestion.ADAPTER_REGISTRY["college_msg_public"] = CollegeMsgTemporalAdapter
    replay_module.time = AcceleratedReplayClock(speedup)
    base_replay = replay_module.ReplayEngine

    class TelemetryReplayEngine(base_replay):
        def __init__(self, config: dict | None = None):
            super().__init__(config)
            self._wall_start: float | None = None
            self._first_window_start = None
            self._emit_lags: list[float] = []
            self._completion_lags: list[float] = []
            self._processing_seconds: list[float] = []

        def replay(self, events):
            for window in super().replay(events):
                if self._first_window_start is None:
                    self._first_window_start = window.start_time
                    self._wall_start = real_time.monotonic()
                assert self._wall_start is not None and self._first_window_start is not None
                expected = max(0.0, (window.start_time - self._first_window_start).total_seconds() / float(speedup))
                emit_elapsed = real_time.monotonic() - self._wall_start
                self._emit_lags.append(max(0.0, emit_elapsed - expected))
                processing_start = real_time.monotonic()
                yield window
                processing_elapsed = real_time.monotonic() - processing_start
                self._processing_seconds.append(processing_elapsed)
                completion_elapsed = real_time.monotonic() - self._wall_start
                self._completion_lags.append(max(0.0, completion_elapsed - expected))

        def stats(self) -> dict[str, Any]:
            payload = dict(super().stats())
            expected_span = 0.0
            if self._first_window_start is not None and self.windows_emitted > 0:
                expected_span = max(0.0, (self.windows_emitted - 1) * self.window_seconds / float(speedup))
            payload.update({
                "replay_mode": "real_time",
                "wall_clock_speedup": float(speedup),
                "actual_windows_per_second": (
                    float(self.windows_emitted / sum(self._processing_seconds))
                    if sum(self._processing_seconds) > 0 else None
                ),
                "expected_wall_clock_span_seconds": expected_span,
                "mean_emit_lag_seconds": float(sum(self._emit_lags) / len(self._emit_lags)) if self._emit_lags else None,
                "max_emit_lag_seconds": float(max(self._emit_lags)) if self._emit_lags else None,
                "mean_completion_lag_seconds": float(sum(self._completion_lags) / len(self._completion_lags)) if self._completion_lags else None,
                "max_completion_lag_seconds": float(max(self._completion_lags)) if self._completion_lags else None,
                "late_emit_windows_over_0_25s": int(sum(value > 0.25 for value in self._emit_lags)),
                "late_completion_windows_over_0_25s": int(sum(value > 0.25 for value in self._completion_lags)),
                "window_processing_mean_seconds": float(sum(self._processing_seconds) / len(self._processing_seconds)) if self._processing_seconds else None,
                "window_processing_max_seconds": float(max(self._processing_seconds)) if self._processing_seconds else None,
                "lag_semantics": "non-negative wall-clock delay versus accelerated event-time schedule; delays expose computation that cannot keep pace",
            })
            return payload

    class TelemetryRepresentationBuilder(representation_module.RepresentationBuilder):
        def __init__(self, config: dict):
            super().__init__(config)
            self.replay = TelemetryReplayEngine(config.get("stream", {}))

        def run_from_events(self, events, max_windows=None, dataset_stats=None):
            result = super().run_from_events(events, max_windows=max_windows, dataset_stats=dataset_stats)
            run_cfg = self.config.get("run", {}) or {}
            REPLAY_TELEMETRY.append({
                "run_id": run_cfg.get("run_id"),
                "dataset_name": (self.config.get("dataset", {}) or {}).get("name"),
                "n_feature_windows": len(result.feature_vectors),
                "n_snapshots": len(result.snapshots),
                **self.replay.stats(),
            })
            return result

    representation_module.ReplayEngine = TelemetryReplayEngine
    orchestrator_module.RepresentationBuilder = TelemetryRepresentationBuilder


def probe_local_lm_studio(mode: str, requested_model: str) -> dict[str, Any]:
    """Probe only localhost; never contacts external LLM services."""
    if mode == "off":
        return {"requested_mode": mode, "enabled": False, "status": "disabled_by_request", "base_url": "http://127.0.0.1:1234"}
    url = "http://127.0.0.1:1234/v1/models"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        data = payload.get("data", []) if isinstance(payload, dict) else []
        models = [str(item.get("id", "")).strip() for item in data if isinstance(item, dict) and str(item.get("id", "")).strip()]
        if not models:
            result = {"requested_mode": mode, "enabled": False, "status": "no_loaded_models", "base_url": "http://127.0.0.1:1234", "model_ids": []}
        else:
            selected = models[0] if requested_model == "auto" else requested_model
            if selected not in models:
                result = {"requested_mode": mode, "enabled": False, "status": "requested_model_not_loaded", "base_url": "http://127.0.0.1:1234", "model_ids": models, "requested_model": selected}
            else:
                result = {"requested_mode": mode, "enabled": True, "status": "local_model_available", "base_url": "http://127.0.0.1:1234", "model_ids": models, "selected_model": selected}
    except Exception as exc:
        result = {"requested_mode": mode, "enabled": False, "status": "localhost_lm_studio_unavailable", "base_url": "http://127.0.0.1:1234", "error": f"{type(exc).__name__}: {exc}"}
    if mode == "on" and not result.get("enabled"):
        raise RuntimeError(f"--agentic on requires a loaded local LM Studio model: {result}")
    return result


def _default_model_overlays() -> list[Path]:
    preferred = [ROOT / "research_model_expansion_overlay.yaml", ROOT / "research_model_expansion_deterministic_overlay.yaml"]
    if all(path.is_file() for path in preferred):
        chosen = preferred.copy()
    else:
        fallback = [ROOT / "multi_model_research_overlay.yaml", ROOT / "collective_state_sensitivity_overlay.yaml", ROOT / "research_completion_overlay.yaml"]
        chosen = [path for path in fallback if path.is_file()]
    # The advanced overlay is scoped to this public-data experiment; frozen-baseline runs are unchanged.
    advanced = ROOT / "research_advanced_models_overlay.yaml"
    if advanced.is_file():
        chosen.append(advanced)
    return chosen


def _parse_seeds(text: str) -> list[int]:
    try:
        seeds = [int(value.strip()) for value in text.split(",") if value.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not seeds or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("provide one or more unique comma-separated seeds")
    return seeds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="app/config/research.yaml")
    parser.add_argument("--dataset-file", default=None, help="Existing SNAP-compatible CollegeMsg .txt/.txt.gz file; defaults to the cached official download")
    parser.add_argument("--offline", action="store_true", help="Do not download the public dataset if it is not cached")
    parser.add_argument("--window-minutes", type=int, default=360, help="Window size in original event time; default 360 (six hours)")
    parser.add_argument("--speedup", type=float, default=10000.0, help="Accelerate only replay waiting, not model computation or event timestamps")
    parser.add_argument("--seeds", type=_parse_seeds, default=[1701, 1801, 1901])
    parser.add_argument("--benchmark", choices=["on", "off"], default="on", help="Benchmark on uses controlled synthetic injections and their generated labels")
    parser.add_argument("--max-windows", type=int, default=None, help="Optional smoke cap; full benchmark normally needs the complete chronology")
    parser.add_argument("--preflight-only", action="store_true", help="Validate the public file, protocol and planned window count, write preflight JSON, and exit before model runs")
    parser.add_argument("--confirmatory-holdout", action="store_true", help="Create a hash-bound one-shot confirmatory protocol lock before fitting/evaluation. Requires a new --output-root, full chronology, benchmark on and representation parity enabled.")
    parser.add_argument("--agentic", choices=["auto", "on", "off"], default="auto", help="Only localhost LM Studio is allowed; auto enables it only when a model is loaded")
    parser.add_argument("--lm-model", default="auto", help="Loaded localhost model ID, or auto to select the first model reported by LM Studio")
    parser.add_argument("--overlay", action="append", default=[], help="Additional research YAML overlay (may be repeated; public-dataset overlay is applied last)")
    parser.add_argument("--output-root", default="research_runs/public_dataset_realtime")
    parser.add_argument("--source-run", default=None, help="Optional HIGGS/source seed run with features, split and synthetic annotations; enables controlled source-to-public-target transfer evaluation")
    parser.add_argument("--skip-representation-parity", action="store_true", help="Skip the clean same-input baseline-versus-research feature-parity pass")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(asctime)s | %(levelname)s | %(message)s")
    # The underlying configuration files use project-root-relative paths.
    os.chdir(ROOT)
    if args.window_minutes <= 0:
        parser.error("--window-minutes must be positive")
    if not math.isfinite(args.speedup) or args.speedup <= 0:
        parser.error("--speedup must be finite and positive")
    if not (ROOT / args.config).is_file():
        parser.error(f"research config does not exist relative to project root: {args.config}")
    if args.confirmatory_holdout:
        if args.preflight_only or args.benchmark != "on" or args.max_windows is not None:
            parser.error("--confirmatory-holdout requires a full --benchmark on run without --max-windows or --preflight-only")
        if args.skip_representation_parity:
            parser.error("--confirmatory-holdout cannot be combined with --skip-representation-parity")
        if args.output_root == "research_runs/public_dataset_realtime":
            parser.error("--confirmatory-holdout requires an explicit fresh --output-root such as research_runs/public_dataset_confirmatory_v1")

    holdout_lock: dict[str, Any] | None = None
    suite_root: Path | None = None
    try:
        source_run_path = None
        if args.source_run:
            source_run_path = Path(args.source_run).expanduser()
            if not source_run_path.is_absolute():
                source_run_path = ROOT / source_run_path
            source_run_path = source_run_path.resolve()
            required_source_artifacts = [
                source_run_path / "summary.json",
                source_run_path / "representation" / "features.csv",
                source_run_path / "benchmark" / "window_annotations.json",
                source_run_path / "evaluation" / "split.json",
            ]
            missing_source = [str(path) for path in required_source_artifacts if not path.is_file()]
            if missing_source:
                raise FileNotFoundError("source-run artifacts are incomplete: " + ", ".join(missing_source))

        if args.dataset_file:
            dataset_path = Path(args.dataset_file).expanduser().resolve()
            if not dataset_path.is_file():
                raise FileNotFoundError(dataset_path)
            source_info = {"status": "user_supplied_public_file", "path": str(dataset_path), "bytes": dataset_path.stat().st_size, "sha256": sha256_file(dataset_path), "url": None}
        else:
            dataset_path = ROOT / DATASET_RELATIVE_PATH
            source_info = fetch_public_dataset(dataset_path, offline=args.offline)

        # Dynamic registration keeps the patch additive and avoids modifying any frozen baseline file.
        from app.ingestion import ADAPTER_REGISTRY
        from app.ingestion.college_msg_adapter import CollegeMsgTemporalAdapter
        ADAPTER_REGISTRY["college_msg_public"] = CollegeMsgTemporalAdapter

        from app.research.orchestrator import ResearchOrchestrator
        from app.research.robustness import ResearchSeedSuite
        from app.research.protocol_guard import validate_research_config
        from app.research.temporal_protocol import prepare_benchmark_config
        from app.research.benchmark_plan import build_benchmark_plan, estimate_window_count
        from app.research.public_run_integrity import (
            build_public_scientific_readiness,
            finish_confirmatory_holdout_lock,
            prepare_confirmatory_holdout_lock,
            remap_plan_to_occupied_windows,
            run_suite_with_occupied_window_guard,
        )
        import app.research.representation as representation_module

        public_overlay = ROOT / "research_public_dataset_realtime_overlay.yaml"
        if not public_overlay.is_file():
            raise FileNotFoundError(f"Required patch overlay missing: {public_overlay}")
        overlay_paths = _default_model_overlays()
        for raw_overlay in args.overlay:
            custom = Path(raw_overlay).expanduser()
            if not custom.is_absolute():
                custom = ROOT / custom
            if not custom.is_file():
                raise FileNotFoundError(f"Research overlay not found: {custom}")
            overlay_paths.append(custom.resolve())
        overlay_paths.append(public_overlay)

        config_path = Path(args.config).expanduser()
        if not config_path.is_absolute():
            config_path = ROOT / config_path
        config = ResearchOrchestrator.load_config(config_path, overlays=overlay_paths)
        config.setdefault("dataset", {})["name"] = "public_collegemsg_temporal"
        config["dataset"]["adapter"] = "college_msg_public"
        config["dataset"]["file_path"] = str(dataset_path)
        config.setdefault("run", {})["artifact_root"] = str((ROOT / args.output_root).resolve()) if not Path(args.output_root).is_absolute() else args.output_root
        config["run"]["benchmark_mode"] = args.benchmark
        config["stream"]["window_minutes"] = int(args.window_minutes)
        config["stream"]["replay_speed"] = "real_time"
        # Sparse public timelines can contain empty windows. Keep the anomaly
        # definitions and durations unchanged, but place each episode only where
        # original source events exist throughout its full effective span.
        config.setdefault("benchmark", {})["ensure_populated_target_windows"] = True
        if args.max_windows is not None:
            config["run"]["max_windows"] = int(args.max_windows)

        agent_probe = probe_local_lm_studio(args.agentic, args.lm_model)
        agent_cfg = config.setdefault("agentic", {})
        agent_cfg["local_only"] = True
        if agent_probe.get("enabled"):
            agent_cfg["enabled"] = True
            agent_cfg["fallback_only"] = False
            agent_cfg["allow_fallback_on_llm_error"] = True
            agent_cfg.setdefault("lm_studio", {})["enabled"] = True
            agent_cfg["lm_studio"]["base_url"] = "http://127.0.0.1:1234"
            agent_cfg["lm_studio"]["model"] = str(agent_probe["selected_model"])
            agent_cfg["lm_studio"].setdefault("timeout_seconds", 120)
            config.setdefault("mitigation_comparison", {})["enabled"] = True
            config["mitigation_comparison"]["require_agentic"] = True
        elif args.agentic == "auto":
            # No localhost model is loaded: explicitly run the deterministic
            # constrained fallback so it can be evaluated and counted. This
            # is not represented as active LLM inference.
            agent_cfg["enabled"] = True
            agent_cfg["fallback_only"] = True
            agent_cfg["allow_fallback_on_llm_error"] = True
            agent_cfg.setdefault("lm_studio", {})["enabled"] = False
            config.setdefault("mitigation_comparison", {})["enabled"] = False
        else:
            # --agentic off means disable the research agent stage by request.
            agent_cfg["enabled"] = False
            agent_cfg["fallback_only"] = False
            config.setdefault("mitigation_comparison", {})["enabled"] = False
        # Never allow the collective reasoning branch to bypass this localhost-only opt-in.
        config.setdefault("collective_controller", {}).setdefault("reasoner", {})["enabled"] = False

        # Preflight the source without running expensive SNA/model phases.
        adapter = CollegeMsgTemporalAdapter(config["dataset"])
        adapter.load()
        events = list(adapter.iter_events())
        stats = adapter.stats()
        effective_max = args.max_windows if args.max_windows is not None else config.get("run", {}).get("max_windows")
        n_windows = estimate_window_count(events, config.get("stream", {}), effective_max)
        if n_windows <= 0:
            raise ValueError("No replay windows are available after time filters")
        benchmark_cfg = dict(config.get("benchmark", {}) or {})
        prepared_benchmark, temporal_audit = prepare_benchmark_config(benchmark_cfg, full_config=config)
        prepared_benchmark["ensure_populated_target_windows"] = True
        planned_benchmark_summaries: list[dict[str, Any]] = []
        occupied_window_preflight: dict[str, Any] = {"status": "NOT_APPLICABLE", "reason": "benchmark off or disabled"}
        # A smoke preflight is intentionally allowed to use --benchmark off and/or
        # --max-windows. Those flags are forbidden for a labeled policy *run*, but
        # preflight-only never fits a model or reports a performance result.
        smoke_preflight = bool(args.preflight_only and (args.benchmark == "off" or args.max_windows is not None))
        if not smoke_preflight:
            if args.benchmark == "on" and bool(prepared_benchmark.get("enabled", True)):
                plan_audits = []
                for run_seed in args.seeds:
                    seed_benchmark_cfg = dict(prepared_benchmark)
                    seed_benchmark_cfg["_seed_override"] = int(run_seed)
                    raw_plan = build_benchmark_plan(seed_benchmark_cfg, n_windows=n_windows)
                    populated_plan = remap_plan_to_occupied_windows(raw_plan, events, config.get("stream", {}) or {})
                    placement_rows = [{
                        "partition": str(row.get("partition")),
                        "anomaly_type": str(row.get("anomaly_type")),
                        "target_window": int(row.get("target_window")),
                        "effective_duration_windows": int(row.get("effective_duration_windows", row.get("duration_windows", 1))),
                        "seed": int(row.get("seed", 0)),
                    } for row in populated_plan.get("all_injections", [])]
                    plan_digest = hashlib.sha256(json.dumps(placement_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                    plan_audits.append({
                        "outer_model_seed": int(run_seed),
                        "plan_fingerprint": plan_digest,
                        "placements": placement_rows,
                        "occupied_window_audit": populated_plan.get("occupied_window_audit", {}),
                    })
                planned_benchmark_summaries = plan_audits
                occupied_window_preflight = {
                    "status": "PASS",
                    "method": "deterministic_partition_preserving_occupied_window_retargeting",
                    "outer_seed_count": len(plan_audits),
                    "retargeted_placement_count": sum(int((item.get("occupied_window_audit") or {}).get("retargeted_count", 0)) for item in plan_audits),
                    "all_episode_windows_populated": all(bool((item.get("occupied_window_audit") or {}).get("all_episode_source_windows_populated", False)) for item in plan_audits),
                    "per_seed_plans": plan_audits,
                    "claim_boundary": "This preserves the configured anomaly family and duration; it does not turn injected labels into native anomaly labels.",
                }
            protocol_audit = validate_research_config(config, benchmark_mode=args.benchmark, max_windows=args.max_windows)
            protocol_audit["occupied_window_preflight"] = occupied_window_preflight
        else:
            protocol_audit = {
                "status": "smoke_preflight_only_not_policy_evaluated",
                "decision_sensitivity_enabled": bool(config.get("decision_policy_sensitivity", {}).get("enabled", False)),
                "fixed_policy_counterfactual_evaluation_enabled": False,
                "benchmark_mode": args.benchmark,
                "max_windows": args.max_windows,
                "errors": [],
                "note": "This is a dataset/schema/window smoke preflight only. Run without --preflight-only and with benchmark on/full configured windows for protocol validation and model evaluation.",
            }

        expected_simulated_wall_seconds = max(0.0, float(stats.get("timespan_seconds", 0.0)) / float(args.speedup))
        preflight = {
            "schema_version": "public_temporal_replay_preflight_v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": {**source_info, **stats},
            "window_minutes": int(args.window_minutes),
            "estimated_windows": int(n_windows),
            "replay_mode": "real_time_with_accelerated_wall_clock",
            "wall_clock_speedup": float(args.speedup),
            "nominal_wall_clock_duration_seconds": expected_simulated_wall_seconds,
            "seeds": args.seeds,
            "benchmark_mode": args.benchmark,
            "labels": "synthetic controlled-injection labels only; CollegeMsg contains no native anomaly labels in this integration",
            "social_platform_apis_used": False,
            "paid_data_api_used": False,
            "agentic_probe": agent_probe,
            "applied_overlays": [str(x) for x in overlay_paths],
            "temporal_protocol_preflight": temporal_audit,
            "research_protocol_preflight": protocol_audit,
            "occupied_window_injection_plan": occupied_window_preflight,
            "frozen_baseline_expected_hashes": 61,
            "controlled_cross_dataset_source_run": str(source_run_path) if source_run_path else None,
            "controlled_cross_dataset_status": "requested" if source_run_path else "awaiting_source_run",
            "limitations": [
                "This is replay of a public historical event stream, not a live X/Meta feed.",
                "Original event timestamps are used for windowing; only waits are accelerated.",
                "If graph/SNA/model computation is slower than the accelerated schedule, lag telemetry will record it.",
                "Natural anomaly, independent risk-impact and intervention-outcome labels are not supplied by this public dataset integration.",
            ],
        }
        preflight_path = Path(config["run"]["artifact_root"]) / "public_dataset_preflight.json"
        _write_json(preflight_path, preflight)
        if args.preflight_only:
            print("PUBLIC DATASET PREFLIGHT: PASS")
            print(f"Valid events: {stats['total']} | estimated windows: {n_windows} | source SHA-256: {source_info.get('sha256')}")
            print(f"Preflight report: {preflight_path}")
            print("No model execution started.")
            return 0

        # A confirmatory holdout must use a fresh output root: reusing earlier test
        # artifacts under the same root would violate the one-shot declaration.
        artifact_root = Path(config["run"]["artifact_root"]).resolve()
        if args.confirmatory_holdout:
            prior_suites = sorted(artifact_root.glob("suite_*")) if artifact_root.exists() else []
            if prior_suites:
                raise RuntimeError(
                    f"Confirmatory --output-root is not fresh; existing suite artifacts found under {artifact_root}. "
                    "Choose a new dedicated output root so the locked test has not already been inspected."
                )
            critical_sources = {config_path.resolve(), *[path.resolve() for path in overlay_paths], Path(__file__).resolve()}
            for relative in (
                "app/research/benchmark.py", "app/research/benchmark_plan.py",
                "app/research/orchestrator.py", "app/research/temporal_protocol.py",
                "app/research/topology_digital_twin.py", "app/models/registry.py",
                "app/ingestion/college_msg_adapter.py",
            ):
                candidate = ROOT / relative
                if candidate.is_file():
                    critical_sources.add(candidate.resolve())
            # Hash the full active app/research/adapter/agent/mitigation implementation,
            # not only the model files. A holdout lock that omits a threshold, feature,
            # risk, agent or mitigation implementation would not bind the actual protocol.
            for pattern in ("app/**/*.py", "experiments/**/*.py", "scripts/**/*.py"):
                critical_sources.update(
                    path.resolve() for path in ROOT.glob(pattern)
                    if path.is_file() and "__pycache__" not in path.parts and "backups" not in path.parts
                )
            for pattern in ("*.yaml", "app/config/**/*.yaml"):
                critical_sources.update(path.resolve() for path in ROOT.glob(pattern) if path.is_file() and "__pycache__" not in path.parts)
            if source_run_path is not None:
                critical_sources.update(path.resolve() for path in required_source_artifacts if path.is_file())
            holdout_lock = prepare_confirmatory_holdout_lock(
                artifact_root,
                dataset_info={**source_info, **stats, "name": "SNAP CollegeMsg", "native_anomaly_labels_available": False, "total": stats.get("total")},
                config=config,
                source_files=sorted(critical_sources),
                seeds=args.seeds,
                window_minutes=int(args.window_minutes),
                speedup=float(args.speedup),
                n_windows=int(n_windows),
                benchmark_mode=args.benchmark,
                planned_benchmark_summaries=planned_benchmark_summaries,
            )
            print(f"CONFIRMATORY HOLDOUT LOCKED BEFORE MODEL EXECUTION: {holdout_lock['path']}")
            print(f"Lock ID: {holdout_lock['lock_id']} | split: {holdout_lock['chronological_split']} | roster size: {len(holdout_lock['enabled_model_roster'])}")

        # Accelerated clock and telemetry are installed only in this one process.
        install_accelerated_replay(args.speedup)
        suite = ResearchSeedSuite(config, args.seeds)
        suite_summary = run_suite_with_occupied_window_guard(
            suite, max_windows=args.max_windows, benchmark_mode=args.benchmark
        )
        suite_root = Path(suite_summary["artifact_root"]).resolve()
        if holdout_lock is not None:
            all_seed_runs_succeeded = suite_summary.get("n_success") == suite_summary.get("n_requested")
            holdout_lock = finish_confirmatory_holdout_lock(
                holdout_lock,
                suite_root=suite_root,
                completed=bool(all_seed_runs_succeeded),
                error=None if all_seed_runs_succeeded else (
                    f"seed suite incomplete: n_success={suite_summary.get('n_success')} "
                    f"n_requested={suite_summary.get('n_requested')}"
                ),
            )
        telemetry_report = {
            "schema_version": "public_temporal_replay_telemetry_v1",
            "expected_wall_clock_speedup": float(args.speedup),
            "telemetry_records": REPLAY_TELEMETRY,
            "n_records": len(REPLAY_TELEMETRY),
            "interpretation": "High lag indicates compute throughput could not keep up with the accelerated replay schedule; it does not mean events were dropped. Check events/windows counts and source hashes separately.",
        }
        _write_json(suite_root / "public_replay_telemetry.json", telemetry_report)
        transfer_report: dict[str, Any]
        if source_run_path:
            try:
                from scripts.run_controlled_synthetic_generalization import run_controlled_transfer
                transfer_report = run_controlled_transfer(source_run_path, suite_root)
            except Exception as exc:
                logging.getLogger(__name__).exception("Controlled synthetic cross-dataset generalization failed")
                transfer_report = {
                    "schema_version": "controlled_synthetic_cross_dataset_generalization_v1",
                    "status": "FAIL",
                    "source_run": str(source_run_path),
                    "target_suite": str(suite_root),
                    "error": f"{type(exc).__name__}: {exc}",
                    "label_provenance": "synthetic injection labels only",
                }
                _write_json(suite_root / "controlled_synthetic_cross_dataset_generalization.json", transfer_report)
        else:
            transfer_report = {
                "schema_version": "controlled_synthetic_cross_dataset_generalization_v1",
                "status": "AWAITING_SOURCE_RUN",
                "required_argument": "--source-run PATH_TO_HIGGS_SEED_RUN",
                "label_provenance": "synthetic injection labels only",
            }
            _write_json(suite_root / "controlled_synthetic_cross_dataset_generalization_status.json", transfer_report)

        parity_report: dict[str, Any] = {
            "status": "SKIPPED_BY_USER" if args.skip_representation_parity else "NOT_RUN",
            "parity_passed": False,
            "reason": "explicitly skipped" if args.skip_representation_parity else "pending clean same-input replay",
        }
        parity_dir = suite_root.parent / "representation_parity"
        if not args.skip_representation_parity:
            try:
                from scripts.run_public_representation_parity import run_parity
                parity_report = run_parity(
                    dataset_path,
                    parity_dir,
                    window_minutes=int(args.window_minutes),
                    max_windows=None,
                )
                parity_report["status"] = "PASSED" if parity_report.get("parity_passed") else "FAILED"
                parity_report["output_dir"] = str(parity_dir)
            except Exception as exc:
                logging.getLogger(__name__).exception("Clean public representation parity failed")
                parity_report = {
                    "schema_version": "public_clean_representation_parity_v1",
                    "status": "FAILED",
                    "parity_passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "dataset_sha256": source_info.get("sha256"),
                    "output_dir": str(parity_dir),
                }
                _write_json(parity_dir / "parity_report.json", parity_report)

        # Run the topology-aware twin after the detection suite. Its status means
        # the forecast/what-if experiment executed; skill is assessed separately.
        topology_twin_dir = suite_root / "topology_digital_twin"
        try:
            from scripts.run_topology_digital_twin_validation import run as run_topology_twin
            topology_twin_report = run_topology_twin(
                dataset_path, topology_twin_dir,
                window_seconds=int(args.window_minutes) * 60,
                max_windows=args.max_windows,
            )
        except Exception as exc:
            logging.getLogger(__name__).exception("Topology-aware digital-twin evaluation failed")
            topology_twin_report = {
                "schema_version": "topology_digital_twin_v1", "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}",
                "native_anomaly_labels_available": False,
                "output_dir": str(topology_twin_dir),
            }
            _write_json(topology_twin_dir / "topology_twin_report.json", topology_twin_report)

        try:
            from scripts.audit_advanced_research_coverage import build_coverage_report
            advanced_coverage = build_coverage_report(suite_root)
            advanced_coverage_path = suite_root / "advanced_method_coverage.json"
            _write_json(advanced_coverage_path, advanced_coverage)
        except Exception as exc:
            logging.getLogger(__name__).exception("Advanced method coverage audit failed")
            advanced_coverage = {
                "schema_version": "advanced_research_method_coverage_v1", "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}",
            }
            advanced_coverage_path = suite_root / "advanced_method_coverage.json"
            _write_json(advanced_coverage_path, advanced_coverage)

        # This is controlled simulator evidence, not observed real-world causal evidence.
        synthetic_mitigation_report: dict[str, Any]
        synthetic_mitigation_dir = suite_root / "synthetic_mitigation_outcomes"
        synthetic_mitigation_dir.mkdir(parents=True, exist_ok=True)
        try:
            from app.research.synthetic_mitigation_outcomes import run_synthetic_mitigation_outcome_study
            synthetic_mitigation_report = run_synthetic_mitigation_outcome_study(
                synthetic_mitigation_dir,
                seeds=[1701, 1801, 1901, 2001, 2101, 2201, 2301, 2401, 2501, 2601],
            )
        except Exception as exc:
            logging.getLogger(__name__).exception("Controlled synthetic mitigation outcome study failed")
            synthetic_mitigation_report = {
                "schema_version": "synthetic_mitigation_outcomes_v1",
                "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}",
                "not_observed_real_world_intervention_outcomes": True,
            }
            _write_json(synthetic_mitigation_dir / "synthetic_mitigation_outcomes.json", synthetic_mitigation_report)

        holdout_lock_path = Path(str(holdout_lock["path"])) if holdout_lock else None
        if holdout_lock_path and holdout_lock_path.is_file():
            holdout_lock_payload = json.loads(holdout_lock_path.read_text(encoding="utf-8"))
        else:
            holdout_lock_payload = holdout_lock
        readiness_report = build_public_scientific_readiness(
            suite_root,
            dataset_info={**source_info, **stats, "name": "SNAP CollegeMsg", "native_anomaly_labels_available": False},
            agent_probe=agent_probe,
            topology_twin_report=topology_twin_report,
            holdout_lock=holdout_lock_payload,
            run_summary=suite_summary,
        )
        readiness_report["synthetic_mitigation_outcomes"] = {
            "status": synthetic_mitigation_report.get("status", "NOT_EVALUATED"),
            "report_path": str(synthetic_mitigation_dir / "synthetic_mitigation_outcomes.json"),
            "evidence_type": synthetic_mitigation_report.get("evidence_type"),
            "not_observed_real_world_intervention_outcomes": True,
        }
        readiness_report.setdefault("mitigation", {})["synthetic_outcome_evaluation"] = synthetic_mitigation_report.get("status", "NOT_EVALUATED")
        readiness_report["mitigation"]["real_world_outcome_validation"] = "BLOCKED_NO_OBSERVED_INTERVENTION_OUTCOMES"
        readiness_path = suite_root / "scientific_readiness_audit.json"
        _write_json(readiness_path, readiness_report)

        run_manifest = {
            **preflight,
            "controlled_synthetic_cross_dataset_generalization": transfer_report,
            "synthetic_mitigation_outcomes": synthetic_mitigation_report,
            "synthetic_mitigation_outcome_report_path": str(synthetic_mitigation_dir / "synthetic_mitigation_outcomes.json"),
            "suite_id": suite_summary.get("suite_id"),
            "suite_root": str(suite_root),
            "suite_summary": suite_summary,
            "replay_telemetry_path": str(suite_root / "public_replay_telemetry.json"),
            "execution_complete": bool(suite_summary.get("n_success") == suite_summary.get("n_requested")),
            "public_representation_parity": parity_report,
            "topology_digital_twin": topology_twin_report,
            "advanced_method_coverage_path": str(advanced_coverage_path),
            "advanced_method_coverage_status": advanced_coverage.get("status"),
            "confirmatory_holdout_lock": {
                "path": str(holdout_lock_path) if holdout_lock_path else None,
                "lock_id": holdout_lock_payload.get("lock_id") if isinstance(holdout_lock_payload, dict) else None,
                "status": holdout_lock_payload.get("status") if isinstance(holdout_lock_payload, dict) else "NOT_REQUESTED",
            },
            "scientific_readiness_audit_path": str(readiness_path),
            "scientific_readiness_status": readiness_report.get("status"),
            "agentic_inference_evidence": readiness_report.get("agentic_inference", {}),
            "scientific_validation_status": readiness_report.get("status"),
        }
        _write_json(suite_root / "public_dataset_run_manifest.json", run_manifest)
        try:
            from app.research.suite_report import write_report
            report_paths = write_report(str(suite_root), print_markdown=False)
            run_manifest["integrated_report"] = {name: str(path) for name, path in report_paths.items()}
            _write_json(suite_root / "public_dataset_run_manifest.json", run_manifest)
        except Exception as exc:
            logging.getLogger(__name__).exception("Integrated suite report refresh failed")
            run_manifest["integrated_report_error"] = f"{type(exc).__name__}: {exc}"
            _write_json(suite_root / "public_dataset_run_manifest.json", run_manifest)
        print(f"Public dataset temporal replay finished: {suite_root.name}")
        print(f"Dataset rows: {stats['total']} | estimated windows: {n_windows} | time span: {stats['timespan_seconds'] / 86400.0:.2f} days")
        print(f"Nominal replay duration at {args.speedup:g}x: {expected_simulated_wall_seconds:.1f} seconds (compute time is additional)")
        print(f"Successful seed runs: {suite_summary.get('n_success')}/{suite_summary.get('n_requested')}")
        print(f"Agentic mode: {agent_probe.get('status')} | social-platform APIs used: no")
        print(f"Controlled synthetic cross-dataset transfer: {transfer_report.get('status')}")
        print(f"Clean representation parity: {parity_report.get('status')} | report: {parity_report.get('output_dir')}")
        print(f"Topology digital twin: {topology_twin_report.get('status')} | selected forecast: {topology_twin_report.get('forecast_selection', {}).get('selected_model', 'not fitted')}")
        print(f"Synthetic mitigation outcomes: {synthetic_mitigation_report.get('status')} | observed real-world outcomes: no")
        print(f"Advanced method coverage: {advanced_coverage.get('status')} | report: {advanced_coverage_path}")
        print(f"AI Twin scientific gate: {(topology_twin_report.get('scientific_gate') or {}).get('status', 'NOT_EVALUATED')}")
        print(f"Scientific readiness: {readiness_report.get('status')} | report: {readiness_path}")
        print(f"Confirmatory holdout: {(holdout_lock_payload or {}).get('status', 'NOT_REQUESTED') if isinstance(holdout_lock_payload, dict) else 'NOT_REQUESTED'}")
        print(f"Manifest: {suite_root / 'public_dataset_run_manifest.json'}")
        print("Interpretation: CollegeMsg has no native anomaly or independent risk labels; synthetic benchmark scores do not prove natural-anomaly detection, and graph-copy mitigation is not causal outcome evidence.")
        suite_ok = suite_summary.get("n_success") == suite_summary.get("n_requested")
        parity_ok = args.skip_representation_parity or parity_report.get("parity_passed") is True
        transfer_ok = (source_run_path is None) or transfer_report.get("status") == "COMPLETE_REVIEW_REQUIRED"
        twin_ok = topology_twin_report.get("status") in {"COMPLETE_REVIEW_REQUIRED", "SKIPPED_INSUFFICIENT_WINDOWS"}
        coverage_ok = advanced_coverage.get("status") == "SOURCE_COVERAGE_AUDIT_ONLY" and not advanced_coverage.get("added_models_missing")
        return 0 if suite_ok and parity_ok and transfer_ok and twin_ok and coverage_ok else 2
    except Exception as exc:
        if holdout_lock is not None and holdout_lock.get("status") not in {"EVALUATED_DO_NOT_REUSE", "PARTIAL_TEST_EVALUATION_DO_NOT_REUSE"}:
            try:
                from app.research.public_run_integrity import finish_confirmatory_holdout_lock
                holdout_lock = finish_confirmatory_holdout_lock(
                    holdout_lock, suite_root=suite_root, completed=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            except Exception:
                logging.getLogger(__name__).exception("Could not finalize confirmatory holdout lock after failure")
        logging.getLogger(__name__).exception("Public dataset research simulation failed")
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

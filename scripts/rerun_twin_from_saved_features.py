#!/usr/bin/env python3
"""Re-run only the AI Twin on feature/split artifacts already saved by research.py.

This avoids reloading/replaying the raw event stream and retraining the anomaly
model registry. Existing Twin outputs are backed up before replacement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Running `python scripts/...` puts the scripts directory, not the repository
# root, at sys.path[0]. Add the project root so the `app` package is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.research.artifacts import ArtifactManager
from app.research.orchestrator import ResearchOrchestrator
from app.research.twin_surrogate import TemporalTwinSurrogate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, help="Existing research_runs/suite_* directory")
    parser.add_argument("--config", default="app/config/research.yaml")
    parser.add_argument(
        "--overlay", action="append", default=[], metavar="YAML",
        help="Use the same repeatable overlays as the original research run",
    )
    args = parser.parse_args()

    suite_root = Path(args.suite).expanduser().resolve()
    if not suite_root.is_dir():
        print(f"ERROR: suite directory does not exist: {suite_root}", file=sys.stderr)
        return 2

    config = ResearchOrchestrator.load_config(
        Path(args.config), overlays=[Path(item) for item in args.overlay]
    )
    twin_config = dict(config.get("ai_twin", {}) or {})
    if not twin_config.get("enabled", False):
        print(
            "ERROR: ai_twin is disabled in the merged config. Pass the same overlay "
            "used for the original run (e.g. research_completion_overlay.yaml).",
            file=sys.stderr,
        )
        return 2

    seed_dirs = sorted(
        p for p in suite_root.iterdir()
        if p.is_dir() and p.name.startswith("seed_")
    )
    if not seed_dirs:
        print(f"ERROR: no seed_* run directories found in {suite_root}", file=sys.stderr)
        return 2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_root = suite_root / f".twin_quality_v4_backups_{stamp}"
    records: list[dict[str, Any]] = []
    failed = False

    print(f"Suite: {suite_root}")
    print(f"Twin config: {json.dumps(twin_config, sort_keys=True)}")
    print(f"Seed runs found: {len(seed_dirs)}")

    for seed_dir in seed_dirs:
        # `features.csv` is the feature view actually passed into the model
        # registry/Twin; fall back to core features only for older artifacts.
        candidates = [
            seed_dir / "representation" / "features.csv",
            seed_dir / "representation" / "core_features.csv",
        ]
        feature_path = next((path for path in candidates if path.is_file()), None)
        split_path = seed_dir / "evaluation" / "split.json"
        seed_record: dict[str, Any] = {
            "run_id": seed_dir.name,
            "status": "failed",
            "feature_path": str(feature_path) if feature_path else None,
            "split_path": str(split_path),
        }

        print(f"\n--- {seed_dir.name} ---")
        if feature_path is None:
            seed_record["reason"] = "saved representation/features.csv is missing"
            print("ERROR:", seed_record["reason"])
            records.append(seed_record)
            failed = True
            continue
        if not split_path.is_file():
            seed_record["reason"] = "saved evaluation/split.json is missing"
            print("ERROR:", seed_record["reason"])
            records.append(seed_record)
            failed = True
            continue

        try:
            feature_df = pd.read_csv(feature_path)
            split = json.loads(split_path.read_text(encoding="utf-8"))
            train = np.asarray(split["train"], dtype=int)
            validation = np.asarray(split["validation"], dtype=int)
            test = np.asarray(split["test"], dtype=int)
            max_index = max(int(train.max()), int(validation.max()), int(test.max()))
            if max_index >= len(feature_df):
                raise ValueError(
                    f"split index {max_index} exceeds feature rows ({len(feature_df)})"
                )

            # Preserve the previous Twin result, if one exists, before replacing it.
            refreshable = [
                seed_dir / "twin" / "twin_surrogate.json",
                seed_dir / "twin" / "twin_test_predictions.csv",
                seed_dir / "phases" / "remaining_phases.json",
                seed_dir / "summary.json",
                seed_dir / "manifest.json",
            ]
            for old in refreshable:
                if old.is_file():
                    backup = backup_root / seed_dir.name / old.relative_to(seed_dir)
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(old, backup)

            manager = ArtifactManager(root=seed_dir.parent, run_id=seed_dir.name)
            result = TemporalTwinSurrogate(twin_config).run(
                feature_df=feature_df,
                train_idx=train,
                val_idx=validation,
                test_idx=test,
                artifact_manager=manager,
            )
            if result.get("status") != "complete":
                raise RuntimeError(f"Twin returned status={result.get('status')}: {result}")

            # Keep the seed summary and phase report in sync with the refreshed
            # Twin artifacts; preserve the original run manifest as a snapshot
            # plus an explicit post-hoc refresh record.
            refresh_record = {
                "patch": "temporal_sna_twin_rolling_cv_patch_v4",
                "refreshed_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_features": str(feature_path.relative_to(seed_dir)),
                "source_split": str(split_path.relative_to(seed_dir)),
                "selection_partition": result.get("selected_forecast", {}).get("selection_partition"),
                "selection_cv": result.get("selection_cv"),
                "held_out_test_used_for_selection": False,
                "quality_status": result.get("quality_status"),
                "candidate_test_skill": result.get("test_rmse_skill_vs_persistence"),
                "ridge_test_skill": result.get("candidate_models", {}).get("ridge_residual", {}).get("test_rmse_skill_vs_persistence"),
                "selected_forecaster_counts": result.get("selected_forecast", {}).get("selected_forecaster_counts"),
                "selected_forecast_test_skill": (
                    result.get("selected_forecast", {}).get("test_rmse_skill_vs_persistence")
                ),
                "selection_cv_status": result.get("selection_cv", {}).get("status"),
                "selection_cv_completed_folds": result.get("selection_cv", {}).get("completed_folds"),
                "selection_cv_candidate_skills": {
                    name: value.get("out_of_fold_rmse_skill_vs_persistence")
                    for name, value in result.get("selection_cv", {}).get("candidate_models", {}).items()
                },
            }
            phases_path = seed_dir / "phases" / "remaining_phases.json"
            legacy_refresh_records: list[dict[str, Any]] = []
            if phases_path.is_file():
                phases = json.loads(phases_path.read_text(encoding="utf-8"))
                # Migrate old post-hoc refresh markers out of the canonical phase map.
                # They are provenance events, not separate research phases.
                for key in list(phases):
                    if str(key).startswith("ai_twin_refresh_"):
                        value = phases.pop(key)
                        if isinstance(value, dict):
                            legacy_refresh_records.append(value)
                phases["ai_twin"] = result
                _write_json_atomic(phases_path, phases)

            summary_path = seed_dir / "summary.json"
            manifest_path = seed_dir / "manifest.json"
            prior_manifest_history: list[dict[str, Any]] = []
            if manifest_path.is_file():
                try:
                    prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(prior_manifest.get("posthoc_twin_refreshes"), list):
                        prior_manifest_history = [
                            item for item in prior_manifest["posthoc_twin_refreshes"]
                            if isinstance(item, dict)
                        ]
                except (OSError, json.JSONDecodeError):
                    prior_manifest_history = []
            summary = None
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                remaining = summary.setdefault("remaining_phases", {})
                if isinstance(remaining, dict):
                    remaining["ai_twin"] = result
                summary["ai_twin"] = result
                history = summary.setdefault("posthoc_twin_refreshes", [])
                if not isinstance(history, list):
                    history = []
                    summary["posthoc_twin_refreshes"] = history
                # Preserve migrated event history and avoid duplicate records on rerun.
                known = {
                    json.dumps(item, sort_keys=True, default=str, separators=(",", ":"))
                    for item in history if isinstance(item, dict)
                }
                for event in [*prior_manifest_history, *legacy_refresh_records, refresh_record]:
                    token = json.dumps(event, sort_keys=True, default=str, separators=(",", ":"))
                    if token not in known:
                        history.append(event)
                        known.add(token)
                _write_json_atomic(summary_path, summary)

            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if summary is not None:
                    manifest["summary"] = summary
                history = manifest.setdefault("posthoc_twin_refreshes", [])
                if not isinstance(history, list):
                    history = []
                    manifest["posthoc_twin_refreshes"] = history
                known = {
                    json.dumps(item, sort_keys=True, default=str, separators=(",", ":"))
                    for item in history if isinstance(item, dict)
                }
                for event in [*legacy_refresh_records, refresh_record]:
                    token = json.dumps(event, sort_keys=True, default=str, separators=(",", ":"))
                    if token not in known:
                        history.append(event)
                        known.add(token)
                _write_json_atomic(manifest_path, manifest)

            old_report = seed_dir / "twin" / "twin_surrogate.json"
            old_predictions = seed_dir / "twin" / "twin_test_predictions.csv"
            seed_record.update({
                "status": "complete",
                "feature_rows": int(len(feature_df)),
                "train_windows": int(len(train)),
                "validation_windows": int(len(validation)),
                "test_windows": int(len(test)),
                "features_sha256": _sha256(feature_path),
                "split_sha256": _sha256(split_path),
                "twin_report_sha256": _sha256(old_report),
                "predictions_sha256": _sha256(old_predictions),
                "quality_status": result.get("quality_status"),
                "candidate_test_skill": result.get("test_rmse_skill_vs_persistence"),
                "ridge_test_skill": result.get("candidate_models", {}).get("ridge_residual", {}).get("test_rmse_skill_vs_persistence"),
                "selected_forecaster_counts": result.get("selected_forecast", {}).get("selected_forecaster_counts"),
                "selected_forecast_test_skill": (
                    result.get("selected_forecast", {}).get("test_rmse_skill_vs_persistence")
                ),
                "selected_candidate_feature_count": (
                    result.get("selected_forecast", {}).get("selected_candidate_feature_count")
                ),
                "persistence_fallback_feature_count": (
                    result.get("selected_forecast", {}).get("persistence_fallback_feature_count")
                ),
                "selection_cv_status": result.get("selection_cv", {}).get("status"),
                "selection_cv_completed_folds": result.get("selection_cv", {}).get("completed_folds"),
                "selection_cv_candidate_skills": {
                    name: value.get("out_of_fold_rmse_skill_vs_persistence")
                    for name, value in result.get("selection_cv", {}).get("candidate_models", {}).items()
                },
            })
            print("Status: complete")
            print("Quality status:", seed_record["quality_status"])
            print("Candidate test skill:", seed_record["candidate_test_skill"])
            print("Selected forecast test skill:", seed_record["selected_forecast_test_skill"])
            print("Selection CV status:", result.get("selection_cv", {}).get("status"))
            print("Selection CV folds:", result.get("selection_cv", {}).get("completed_folds"))
            print("Selection CV candidate skills:", seed_record["selection_cv_candidate_skills"])
            print("Selected validation skill:", result.get("selected_forecast", {}).get("validation_rmse_skill_vs_persistence"))
            print("Selection partition:", result.get("selected_forecast", {}).get("selection_partition"))
            print("Selected forecaster counts:",
                  result.get("selected_forecast", {}).get("selected_forecaster_counts"))
            print("Persistence fallback features:",
                  seed_record["persistence_fallback_feature_count"])
        except Exception as exc:
            seed_record["reason"] = f"{type(exc).__name__}: {exc}"
            print("ERROR:", seed_record["reason"])
            failed = True

        records.append(seed_record)

    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "suite_id": suite_root.name,
        "patch": "temporal_sna_twin_rolling_cv_patch_v4",
        "purpose": "compare residual MLP and regularized Ridge using expanding-window training-only CV with a per-feature persistence fallback",
        "uses_existing_features_and_splits": True,
        "raw_event_stream_replayed": False,
        "anomaly_models_retrained": False,
        "backup_root": str(backup_root) if backup_root.exists() else None,
        "runs": records,
        "all_runs_complete": bool(records) and all(r.get("status") == "complete" for r in records),
    }
    manifest_path = suite_root / "twin_quality_v4_rerun_manifest.json"
    _write_json_atomic(manifest_path, manifest)
    print(f"\nRerun manifest: {manifest_path}")
    if backup_root.exists():
        print(f"Previous Twin artifacts backed up to: {backup_root}")
    if failed or not manifest["all_runs_complete"]:
        print("Twin-only rerun incomplete; inspect the per-seed errors above.", file=sys.stderr)
        return 1
    print(f"Twin-only rerun complete for {len(records)} seed run(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

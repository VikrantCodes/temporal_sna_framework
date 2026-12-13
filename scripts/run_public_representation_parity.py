#!/usr/bin/env python3
"""Compare clean public-dataset features from the traditional Pipeline and research representation.

The same public file, event adapter, window size, preprocessing, graph, SNA, and feature configs
are used in both paths. Synthetic injection is disabled. The baseline Pipeline is instantiated
with persistence disabled and counterfactual action evaluation disabled, so this command does not
write to the production database or execute interventions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_frame(feature_vectors):
    import pandas as pd
    return pd.DataFrame([fv.to_flat_dict() for fv in feature_vectors]).sort_values("window_id").reset_index(drop=True)


def run_parity(dataset_file: Path, output_dir: Path, *, window_minutes: int = 360, max_windows: int | None = None) -> dict[str, Any]:
    import pandas as pd
    import yaml
    from app.ingestion import ADAPTER_REGISTRY
    from app.ingestion.college_msg_adapter import CollegeMsgTemporalAdapter
    from app.pipeline import Pipeline
    from app.research.orchestrator import ResearchOrchestrator
    from app.research.representation import RepresentationBuilder
    from app.research.representation_parity import compare_feature_frames
    from scripts.run_public_dataset_realtime_simulation import _default_model_overlays

    dataset_file = dataset_file.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not dataset_file.is_file():
        raise FileNotFoundError(dataset_file)
    if window_minutes <= 0:
        raise ValueError("window_minutes must be positive")
    ADAPTER_REGISTRY["college_msg_public"] = CollegeMsgTemporalAdapter

    public_overlay = ROOT / "research_public_dataset_realtime_overlay.yaml"
    if not public_overlay.is_file():
        raise FileNotFoundError(public_overlay)
    overlays = _default_model_overlays() + [public_overlay]
    research_cfg = ResearchOrchestrator.load_config(ROOT / "app/config/research.yaml", overlays=overlays)
    research_cfg.setdefault("dataset", {}).update({
        "name": "public_collegemsg_temporal", "adapter": "college_msg_public", "file_path": str(dataset_file),
        "allow_self_loops": False, "deduplicate": True,
    })
    research_cfg.setdefault("stream", {}).update({
        "window_minutes": int(window_minutes), "replay_speed": "fast", "start_time": None, "end_time": None,
        "max_windows": max_windows,
    })
    research_cfg.setdefault("sna_extended", {})["enabled"] = False
    research_cfg["sna_extended"]["include_in_model_features"] = False

    # Reference path: the production/traditional Pipeline uses the same cleaned source,
    # replay, graph/SNA, and TemporalFeatureExtractor components but no database writes.
    settings_path = ROOT / "app/config/settings.yaml"
    baseline_cfg = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
    for key in ("dataset", "preprocessing", "stream", "graph", "sna", "features"):
        baseline_cfg[key] = json.loads(json.dumps(research_cfg.get(key, baseline_cfg.get(key, {})), default=str))
    baseline_cfg["dataset"].update({"name": "public_collegemsg_temporal", "adapter": "college_msg_public", "file_path": str(dataset_file)})
    baseline_cfg["stream"].update({"window_minutes": int(window_minutes), "replay_speed": "fast", "max_windows": max_windows})
    baseline_cfg.setdefault("agent", {}).update({"enabled": False, "diagnostic_skip_llm": True})
    baseline_cfg.setdefault("mitigation", {})["cf_enabled_for_risks"] = []

    logger = logging.getLogger("public_representation_parity")
    logger.info("Building clean reference with app.pipeline.Pipeline (persist=False)")
    baseline_pipeline = Pipeline(baseline_cfg, persist=False)
    reference_rows = []
    for result in baseline_pipeline.run(max_windows=max_windows):
        reference_rows.append(result.feature_vector.to_flat_dict())
    reference = pd.DataFrame(reference_rows).sort_values("window_id").reset_index(drop=True)
    if reference.empty:
        raise ValueError("baseline Pipeline produced no feature windows")

    logger.info("Building clean candidate with app.research.representation.RepresentationBuilder")
    research_builder = RepresentationBuilder(research_cfg)
    research_result = research_builder.run(max_windows=max_windows)
    candidate = feature_frame(research_result.feature_vectors)
    if candidate.empty:
        raise ValueError("research RepresentationBuilder produced no feature windows")

    report, detail = compare_feature_frames(
        reference, candidate, key="window_id",
        atol=float(research_cfg.get("representation_parity", {}).get("atol", 1e-10)),
        rtol=float(research_cfg.get("representation_parity", {}).get("rtol", 1e-8)),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_path = output_dir / "clean_baseline_reference_features.csv"
    candidate_path = output_dir / "clean_research_candidate_features.csv"
    details_path = output_dir / "feature_parity_differences.csv"
    report_path = output_dir / "parity_report.json"
    reference.to_csv(reference_path, index=False)
    candidate.to_csv(candidate_path, index=False)
    detail.to_csv(details_path, index=False)
    source_sha = sha256_file(dataset_file)
    report.update({
        "schema_version": "public_clean_representation_parity_v1",
        "dataset": "SNAP CollegeMsg public temporal network",
        "dataset_file": str(dataset_file),
        "dataset_sha256": source_sha,
        "window_minutes": int(window_minutes),
        "replay_mode": "fast_no_synthetic_injection",
        "max_windows": max_windows,
        "reference_path": str(reference_path),
        "candidate_path": str(candidate_path),
        "details_path": str(details_path),
        "reference_origin": "existing app.pipeline.Pipeline code path with persistence disabled and counterfactual evaluation gated off",
        "candidate_origin": "app.research.representation.RepresentationBuilder clean replay",
        "reference_rows": int(len(reference)),
        "candidate_rows": int(len(candidate)),
        "data_same_source_sha256": source_sha,
        "frozen_baseline_paths_modified": 0,
        "synthetic_injection_enabled": False,
        "llm_or_paid_api_used": False,
        "limitations": [
            "This verifies representation parity between the existing traditional Pipeline path and research representation path on the same clean public input; it does not independently establish anomaly-detection quality.",
            "It tests the currently installed code paths and configuration, not a historic binary build of every frozen baseline file.",
        ],
    })
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-file", default="data/public/CollegeMsg.txt.gz")
    parser.add_argument("--output-dir", default="research_runs/public_dataset_realtime/representation_parity")
    parser.add_argument("--window-minutes", type=int, default=360)
    parser.add_argument("--max-windows", type=int, default=None, help="Use only for a smoke test; final parity should compare all windows")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(asctime)s | %(levelname)s | %(message)s")
    os.chdir(ROOT)
    dataset_file = Path(args.dataset_file)
    if not dataset_file.is_absolute():
        dataset_file = ROOT / dataset_file
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    report = run_parity(dataset_file, output_dir, window_minutes=args.window_minutes, max_windows=args.max_windows)
    print("PUBLIC REPRESENTATION PARITY:", report["status"], "| windows:", report["matched_window_count"], "| features:", report.get("feature_count"))
    print("Report:", output_dir / "parity_report.json")
    return 0 if report.get("parity_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())

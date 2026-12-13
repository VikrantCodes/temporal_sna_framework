#!/usr/bin/env python
"""
Traditional Baseline Freeze Script
==================================
Read-only. Computes SHA-256 hashes of all files that define the
traditional baseline, verifies the frozen run's database state,
checks that Tier 1/2/3 frozen artifacts are present, and writes
FULL_BASELINE_FREEZE_MANIFEST.json.

Does NOT modify any file in app/, experiments/tier1/, experiments/tier2/,
experiments/tier3/, or the production database.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(r"C:\Users\tanay\temporal_sna_framework")
RUN_ID = "4da9cd5a52b4"
DATASET_PATH = PROJECT_ROOT / "data/raw/higgs-activity_time.txt"
DB_PATH = PROJECT_ROOT / "data/db/sna_framework.db"

SOURCE_RUN_DIR = PROJECT_ROOT / "experiments/full_higgs_baseline/20261001_075733"
ANALYSIS_DIR = PROJECT_ROOT / "experiments/full_higgs_baseline_analysis"
POST_FIX_50K_DIR = PROJECT_ROOT / "experiments/post_fix_50k"

TIER1_DIR = PROJECT_ROOT / "experiments/tier1"
TIER2_DIR = PROJECT_ROOT / "experiments/tier2"
TIER3_DIR = PROJECT_ROOT / "experiments/tier3"
TIER3_FROZEN_RUN = PROJECT_ROOT / "experiments/results/tier3_20260918_203702_bb1dc4"

OUT_MANIFEST = ANALYSIS_DIR / "FULL_BASELINE_FREEZE_MANIFEST.json"

# ---------------------------------------------------------------------------
# Files to hash (globs allowed)
# ---------------------------------------------------------------------------
SOURCE_GLOBS = [
    "app/pipeline.py",
    "app/features/*.py",
    "app/features/temporal_features.py",
    "app/anomaly/*.py",
    "app/risk/*.py",
    "app/mitigation/*.py",
    "app/agent/*.py",
    "app/streaming/*.py",
    "app/graph/*.py",
    "app/storage/*.py",
    "app/ingestion/*.py",
    "app/preprocessing/*.py",
    "app/core/*.py",
    "app/sna/*.py",
    "app/config/settings.yaml",
]

RUN_ARTIFACTS = [
    SOURCE_RUN_DIR / "run_summary.json",
    SOURCE_RUN_DIR / "windows.jsonl",
    SOURCE_RUN_DIR / "run.log",
]

ANALYSIS_ARTIFACTS = [
    ANALYSIS_DIR / "FULL_BASELINE_MANIFEST.json",
    ANALYSIS_DIR / "audit/AUDIT.json",
    ANALYSIS_DIR / "findings.md",
    ANALYSIS_DIR / "per_window_flat.csv",
]

# Files we do NOT want to hash (dev noise, caches)
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def expand_globs(globs: list[str]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for g in globs:
        for p in PROJECT_ROOT.glob(g):
            if p.is_file() and p.suffix not in EXCLUDE_SUFFIXES:
                if p not in seen:
                    seen.add(p)
                    out.append(p)
    return sorted(out)


def hash_many(paths: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in paths:
        if not p.exists():
            out[str(p.relative_to(PROJECT_ROOT))] = "<MISSING>"
            continue
        out[str(p.relative_to(PROJECT_ROOT))] = sha256(p)
    return out


# ---------------------------------------------------------------------------
# Database verification
# ---------------------------------------------------------------------------
def verify_database() -> dict:
    con = sqlite3.connect(DB_PATH)
    try:
        counts = {}
        for t in [
            "window_metrics", "feature_vectors", "anomaly_events",
            "risk_assessments", "action_decisions", "mitigation_results",
        ]:
            counts[t] = int(
                con.execute(
                    f"SELECT COUNT(*) FROM {t} WHERE run_id = ?", (RUN_ID,)
                ).fetchone()[0]
            )
        ids = [r[0] for r in con.execute(
            "SELECT window_id FROM window_metrics WHERE run_id = ? ORDER BY window_id",
            (RUN_ID,),
        )]
        run_row = con.execute(
            "SELECT run_id, started_at, finished_at, n_windows, n_anomalies, n_accepted "
            "FROM runs WHERE run_id = ?", (RUN_ID,),
        ).fetchone()
    finally:
        con.close()

    contiguous = (
        len(ids) > 0
        and ids == list(range(ids[0], ids[0] + len(ids)))
    )
    expected = 672
    return {
        "run_id": RUN_ID,
        "row_counts": counts,
        "all_tables_aligned": all(v == expected for v in counts.values()),
        "expected_per_table": expected,
        "window_id_range": [ids[0], ids[-1]] if ids else None,
        "window_ids_contiguous": contiguous,
        "run_row": {
            "run_id": run_row[0],
            "started_at": run_row[1],
            "finished_at": run_row[2],
            "n_windows": run_row[3],
            "n_anomalies": run_row[4],
            "n_accepted": run_row[5],
        } if run_row else None,
    }


# ---------------------------------------------------------------------------
# Frozen artifact presence
# ---------------------------------------------------------------------------
def check_frozen_artifacts() -> dict:
    def safe_exists(p: Path) -> bool:
        return p.exists()

    tier3_freeze = TIER3_FROZEN_RUN / "tier3" / "TIER3_FREEZE_MANIFEST.json"
    tier3_analysis = PROJECT_ROOT / "experiments/tier3/final_analysis"

    return {
        "tier1_dir_present": safe_exists(TIER1_DIR),
        "tier2_dir_present": safe_exists(TIER2_DIR),
        "tier3_dir_present": safe_exists(TIER3_DIR),
        "tier3_frozen_run_dir_present": safe_exists(TIER3_FROZEN_RUN),
        "tier3_freeze_manifest_present": safe_exists(tier3_freeze),
        "tier3_analysis_dir_present": safe_exists(tier3_analysis),
        "tier3_figures_dir_present": safe_exists(tier3_analysis / "figures"),
        "tier3_tables_dir_present": safe_exists(tier3_analysis / "tables"),
        "tier3_findings_present": safe_exists(tier3_analysis / "reports" / "findings.md"),
        "note": "Presence verified only. Hashes of Tier 3 frozen artifacts are "
                "recorded in TIER3_FREEZE_MANIFEST.json in the frozen run "
                "directory; this script does not re-hash them.",
    }


# ---------------------------------------------------------------------------
# Build manifest
# ---------------------------------------------------------------------------
def build_manifest() -> dict:
    freeze_ts = datetime.now(timezone.utc).isoformat()

    # Read run summary
    run_summary = json.loads(
        (SOURCE_RUN_DIR / "run_summary.json").read_text(encoding="utf-8")
    )

    # Config summary
    import yaml
    cfg = yaml.safe_load(
        (PROJECT_ROOT / "app/config/settings.yaml").read_text(encoding="utf-8")
    )

    # Hashes
    source_hashes = hash_many(expand_globs(SOURCE_GLOBS))
    run_hashes = hash_many(RUN_ARTIFACTS)
    analysis_hashes = hash_many(ANALYSIS_ARTIFACTS)

    all_hashes = {}
    all_hashes.update(source_hashes)
    all_hashes.update(run_hashes)
    all_hashes.update(analysis_hashes)

    # DB state
    db_state = verify_database()

    # Frozen artifacts
    frozen = check_frozen_artifacts()

    manifest = {
        "freeze_status": "FROZEN",
        "freeze_timestamp_utc": freeze_ts,
        "freeze_label": "TRADITIONAL_BASELINE_v1",

        "run_id": RUN_ID,
        "run_summary_source": str(SOURCE_RUN_DIR / "run_summary.json"),

        "dataset": {
            "path": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
            "source_line_count": 563069,
            "valid_events": run_summary["n_events_processed"],
            "skipped_lines": 563069 - run_summary["n_events_processed"],
            "skipped_percent": round(
                100.0 * (563069 - run_summary["n_events_processed"]) / 563069, 4
            ),
        },

        "run_scope": {
            "window_count": run_summary["n_windows"],
            "warmup_windows": 22,
            "online_windows": run_summary["n_windows"] - 22,
            "first_timestamp": run_summary["first_timestamp"],
            "last_timestamp": run_summary["last_timestamp"],
            "runtime_seconds": run_summary["runtime_seconds"],
            "peak_rss_mb": None,
            "peak_rss_note": "not captured — psutil not installed during run",
        },

        "configuration": {
            "window_minutes": cfg["stream"]["window_minutes"],
            "rolling_window": cfg["features"]["rolling_window"],
            "top_k_nodes": cfg["features"]["top_k_nodes"],
            "min_history_windows": cfg["anomaly"]["min_history_windows"],

            "active_detectors": ["zscore", "ewma"],
            "isolation_forest_enabled": False,

            "zscore": {
                "enabled": cfg["anomaly"]["detectors"]["zscore"]["enabled"],
                "z_threshold": cfg["anomaly"]["detectors"]["zscore"]["z_threshold"],
                "top_k": cfg["anomaly"]["detectors"]["zscore"]["top_k"],
                "score_cap": cfg["anomaly"]["detectors"]["zscore"]["score_cap"],
            },
            "ewma": {
                "enabled": cfg["anomaly"]["detectors"]["ewma"]["enabled"],
                "alpha": cfg["anomaly"]["detectors"]["ewma"]["alpha"],
                "beta": cfg["anomaly"]["detectors"]["ewma"]["beta"],
                "cusum_k": cfg["anomaly"]["detectors"]["ewma"]["cusum_k"],
                "cusum_h": cfg["anomaly"]["detectors"]["ewma"]["cusum_h"],
                "score_cap": cfg["anomaly"]["detectors"]["ewma"]["score_cap"],
            },
            "fusion_weights": cfg["anomaly"]["fusion"]["weights"],

            "risk": {
                "persistence_window": cfg["risk"]["persistence_window"],
                "weights": cfg["risk"]["weights"],
                "thresholds": cfg["risk"]["thresholds"],
            },

            "mitigation": {
                "max_attempts": cfg["mitigation"]["max_attempts"],
                "lambda_cost": cfg["mitigation"]["lambda_cost"],
                "accept_threshold": cfg["mitigation"]["accept_threshold"],
                "cf_enabled_for_risks": cfg["mitigation"]["cf_enabled_for_risks"],
            },
        },

        "deterministic_fix": {
            "temporal_features_sorted_sets": True,
            "mitigation_sorted_targets": True,
            "verified_by_post_fix_50k_regression": True,
            "fix_files": [
                "app/features/temporal_features.py",
                "app/mitigation/actions.py",
            ],
        },

        "artifacts": {
            "source_run_dir": str(SOURCE_RUN_DIR.relative_to(PROJECT_ROOT)),
            "analysis_dir": str(ANALYSIS_DIR.relative_to(PROJECT_ROOT)),
            "post_fix_50k_dir": str(POST_FIX_50K_DIR.relative_to(PROJECT_ROOT)),
            "database_path": str(DB_PATH.relative_to(PROJECT_ROOT)),
        },

        "reproducibility": {
            "post_fix_50k_regression": {
                "windows_identical": 279,
                "total_windows": 279,
                "differing": 0,
                "status": "PASSED",
                "evidence_dir": str(POST_FIX_50K_DIR.relative_to(PROJECT_ROOT)),
            },
        },

        "database_state": db_state,
        "frozen_artifact_protection": frozen,

        "hashes_sha256": all_hashes,
        "hash_counts": {
            "source_files": len(source_hashes),
            "run_artifacts": len(run_hashes),
            "analysis_artifacts": len(analysis_hashes),
            "total": len(all_hashes),
        },

        "limitations": [
            "Peak RSS not captured during the run.",
            "No git repository exists; hashes serve as the manual baseline snapshot.",
            "No ground-truth labels for the Higgs temporal dataset at window level; "
            "analysis is descriptive.",
            "The 33M figure in the original project handoff was incorrect — the "
            "actual dataset is the 563,069-line Higgs temporal activity file.",
        ],

        "handoff_document": "BASELINE_HANDOFF.md",
    }

    return manifest


def main() -> None:
    if not SOURCE_RUN_DIR.exists():
        raise SystemExit(f"Source run dir not found: {SOURCE_RUN_DIR}")
    if not ANALYSIS_DIR.exists():
        raise SystemExit(f"Analysis dir not found: {ANALYSIS_DIR}")

    manifest = build_manifest()
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=" * 78)
    print("TRADITIONAL BASELINE FREEZE")
    print("=" * 78)
    print(f"Freeze status       : {manifest['freeze_status']}")
    print(f"Freeze timestamp    : {manifest['freeze_timestamp_utc']}")
    print(f"Run ID              : {manifest['run_id']}")
    print(f"Dataset             : {manifest['dataset']['path']}")
    print(f"Valid events        : {manifest['dataset']['valid_events']}")
    print(f"Skipped lines       : {manifest['dataset']['skipped_lines']} "
          f"({manifest['dataset']['skipped_percent']}%)")
    print(f"Windows             : {manifest['run_scope']['window_count']} "
          f"(warm-up: {manifest['run_scope']['warmup_windows']}, "
          f"online: {manifest['run_scope']['online_windows']})")
    print(f"Runtime             : {manifest['run_scope']['runtime_seconds']:.1f} s")
    print(f"Peak RSS            : {manifest['run_scope']['peak_rss_note']}")
    print()
    print("Database state:")
    for t, c in manifest["database_state"]["row_counts"].items():
        marker = "OK" if c == manifest["database_state"]["expected_per_table"] else "FAIL"
        print(f"  [{marker}] {t:24s} {c}")
    print(f"  window_ids_contiguous : {manifest['database_state']['window_ids_contiguous']}")
    print()
    print("Frozen artifact protection:")
    for k, v in manifest["frozen_artifact_protection"].items():
        if k == "note":
            continue
        print(f"  [{('OK  ' if v else 'MISS')}] {k}")
    print()
    print("Hash counts:")
    for k, v in manifest["hash_counts"].items():
        print(f"  {k:22s} {v}")
    print()
    print(f"Manifest written to : {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
"""Create a lightweight overlay for an explicitly requested real research-job smoke."""
from __future__ import annotations

import argparse
from pathlib import Path
import yaml


def build_overlay() -> dict:
    """One small, deterministic classical model; no benchmark or agent claims."""
    return {
        # The research CLI reads the HIGGS input before applying window limits;
        # explicitly cap source ingestion as well so this remains a true smoke run.
        "dataset": {
            "mode": "sample",
            "sample": {"max_events": 1000, "strategy": "chronological_head", "prefetch_multiplier": 5, "seed": 42},
        },
        "run": {"max_windows": 20},
        "benchmark": {"enabled": False},
        "agentic": {"enabled": False, "local_only": True},
        "risk_learning": {"enabled": False},
        "mitigation_comparison": {"enabled": False},
        "twin": {"enabled": False},
        "collective_state": {"enabled": False},
        "decision_sensitivity": {"enabled": False},
        "generalization": {"enabled": False},
        "representation_parity": {"enabled": False},
        "models": {
            "ml.isolation_forest": {
                "enabled": True,
                "family": "ml",
                "n_estimators": 16,
                "contamination": "auto",
                "random_state": 42,
            },
            "ml.one_class_svm": {"enabled": False, "family": "ml"},
            "dl.lstm_autoencoder": {"enabled": False, "family": "dl"},
            "gnn.temporal_gnn": {"enabled": False, "family": "gnn"},
        },
    }


def write_overlay(project_root: str | Path, output: str | Path | None = None) -> Path:
    root = Path(project_root).resolve()
    staging = (root / ".patch_staging").resolve()
    path = Path(output) if output is not None else Path(".patch_staging/research_job_smoke_overlay.yaml")
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    try:
        path.relative_to(staging)
    except ValueError as exc:
        raise ValueError("Research smoke overlay must be written inside .patch_staging") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(build_overlay(), sort_keys=False), encoding="utf-8")
    tmp.replace(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path(".patch_staging/research_job_smoke_overlay.yaml"))
    args = parser.parse_args()
    try:
        path = write_overlay(args.project_root, args.output)
    except Exception as exc:
        parser.exit(2, f"ERROR: {type(exc).__name__}: {exc}\n")
    print("RESEARCH JOB SMOKE OVERLAY: READY")
    print(f"Overlay: {path}")
    print("Benchmark, agentic evaluation and optional research phases are disabled; one small Isolation Forest model is enabled.")
    print("This is a plumbing smoke test, not an evaluation-quality run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

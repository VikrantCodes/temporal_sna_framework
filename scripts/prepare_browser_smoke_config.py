"""Generate an isolated, bounded settings file for dashboard acceptance testing.

The default application configuration uses dataset.mode='full'. This helper
intentionally changes only a derived config inside .patch_staging/ so acceptance
replay cannot accidentally process the full Higgs dataset or touch the normal DB.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml


def build_smoke_config(
    base_config: dict[str, Any],
    *,
    project_root: str | Path,
    max_events: int = 1000,
    max_windows: int = 4,
) -> dict[str, Any]:
    """Return a deep-copied configuration bounded for a local smoke replay."""
    if isinstance(max_events, bool) or not isinstance(max_events, int) or not 1 <= max_events <= 10000:
        raise ValueError("max_events must be an integer in the range 1..10000")
    if isinstance(max_windows, bool) or not isinstance(max_windows, int) or not 1 <= max_windows <= 20:
        raise ValueError("max_windows must be an integer in the range 1..20")

    root = Path(project_root).resolve()
    cfg = copy.deepcopy(base_config)
    dataset = cfg.setdefault("dataset", {})
    dataset["mode"] = "sample"
    sample = dataset.setdefault("sample", {})
    sample["max_events"] = max_events
    sample["strategy"] = "chronological_head"
    sample["prefetch_multiplier"] = min(int(sample.get("prefetch_multiplier", 5) or 5), 5)
    sample.setdefault("seed", 42)

    stream = cfg.setdefault("stream", {})
    stream["max_windows"] = max_windows
    stream["replay_speed"] = "fast"

    # Keep all smoke side effects away from the normal production DB/log paths.
    staging = root / ".patch_staging"
    staging.mkdir(parents=True, exist_ok=True)
    cfg.setdefault("storage", {})["path"] = ".patch_staging/browser_smoke.sqlite"
    cfg.setdefault("logging", {})["file"] = ".patch_staging/browser_smoke.log"

    agent = cfg.setdefault("agent", {})
    agent["require_llm"] = False
    agent["diagnostic_skip_llm"] = True
    if isinstance(agent.get("lm_studio"), dict):
        agent["lm_studio"]["enabled"] = False

    return cfg


def prepare_smoke_config(
    project_root: str | Path,
    *,
    output: str | Path | None = None,
    max_events: int = 1000,
    max_windows: int = 4,
    reset_db: bool = False,
) -> Path:
    """Write a generated config under .patch_staging and optionally reset its DB."""
    root = Path(project_root).resolve()
    base_path = root / "app" / "config" / "settings.yaml"
    if not base_path.is_file():
        raise FileNotFoundError(f"Base application config not found: {base_path}")

    output_path = Path(output) if output is not None else Path(".patch_staging/browser_smoke_settings.yaml")
    if not output_path.is_absolute():
        output_path = root / output_path
    output_path = output_path.resolve()
    staging = (root / ".patch_staging").resolve()
    try:
        output_path.relative_to(staging)
    except ValueError as exc:
        raise ValueError("Smoke config output must be inside the project .patch_staging directory") from exc
    if output_path == staging:
        raise ValueError("Smoke config output must be a file inside .patch_staging")

    raw = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Base settings.yaml must contain a YAML mapping")
    cfg = build_smoke_config(raw, project_root=root, max_events=max_events, max_windows=max_windows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    temporary.replace(output_path)

    if reset_db:
        db_path = (root / cfg["storage"]["path"]).resolve()
        try:
            db_path.relative_to(staging)
        except ValueError as exc:
            raise RuntimeError("Refusing to reset a smoke DB outside .patch_staging") from exc
        for path in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")):
            if path.is_file():
                path.unlink()

    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path(".patch_staging/browser_smoke_settings.yaml"))
    parser.add_argument("--max-events", type=int, default=1000)
    parser.add_argument("--max-windows", type=int, default=4)
    parser.add_argument("--reset-db", action="store_true", help="Delete only the generated smoke DB and its WAL/SHM files")
    args = parser.parse_args()
    try:
        output = prepare_smoke_config(
            args.project_root,
            output=args.output,
            max_events=args.max_events,
            max_windows=args.max_windows,
            reset_db=args.reset_db,
        )
    except Exception as exc:
        parser.exit(2, f"ERROR: {type(exc).__name__}: {exc}\n")
    print("BROWSER SMOKE CONFIG: READY")
    print(f"Config: {output}")
    print(f"Dataset mode: sample; max events: {args.max_events}; max windows: {args.max_windows}")
    print("LLM: disabled for this smoke config")
    print("Database: .patch_staging/browser_smoke.sqlite")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

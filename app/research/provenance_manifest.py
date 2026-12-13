"""Hash-based research provenance helpers; does not certify scientific validity."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SKIP_DIRS = {
    ".git", ".pytest_cache", "__pycache__", "venv", ".venv", "env",
    "node_modules", "build", "dist", "research_runs", "data", "backups",
}
SKIP_PART_PREFIXES = (".patch_staging", ".patch-backup",)
SECRET_FILENAMES = {".env", ".env.local", ".env.production", "credentials.json", "secrets.json"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=2, check=False,
        )
        return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def list_code_files(root: str | Path) -> list[Path]:
    base = Path(root).expanduser().resolve()
    files: set[Path] = set()
    for dirname in ("app", "scripts", "experiments", "tests"):
        start = base / dirname
        if not start.is_dir():
            continue
        for path in start.rglob("*.py"):
            rel = path.relative_to(base)
            if any(part in SKIP_DIRS or part.startswith(SKIP_PART_PREFIXES) for part in rel.parts):
                continue
            if path.name.startswith(".") or path.name in SECRET_FILENAMES:
                continue
            files.add(path)
    for pattern in ("*.py", "*.yaml", "*.yml", "pytest.ini", "requirements*.txt"):
        for path in base.glob(pattern):
            if path.is_file() and path.name not in SECRET_FILENAMES and not path.name.startswith("."):
                files.add(path)
    return sorted(files, key=lambda p: p.relative_to(base).as_posix())


def hash_paths(root: str | Path, paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    base = Path(root).expanduser().resolve()
    result = []
    for raw in paths:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = base / path
        path = path.resolve()
        try:
            display_path = path.relative_to(base).as_posix()
        except ValueError:
            # Datasets may intentionally live outside the checkout. Record their
            # absolute path and hash; the caller explicitly supplied this input.
            display_path = str(path)
        if not path.is_file():
            result.append({"path": display_path, "status": "MISSING", "sha256": None, "bytes": None})
        else:
            result.append({"path": display_path, "status": "HASHED", "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return result


def build_provenance_manifest(
    project_root: str | Path,
    *,
    input_files: Iterable[str | Path] = (),
    config_files: Iterable[str | Path] = (),
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    seed_roster: Iterable[int] = (),
    declared_splits: dict[str, Any] | None = None,
    declared_command: Iterable[str] = (),
    claims: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    baseline = root / "experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json"
    baseline_hash = None
    baseline_entries = None
    if baseline.is_file():
        baseline_hash = sha256_file(baseline)
        try:
            obj = json.loads(baseline.read_text(encoding="utf-8"))
            baseline_entries = len(obj.get("hashes_sha256", {}))
        except (OSError, json.JSONDecodeError, AttributeError):
            baseline_entries = None
    code_files = list_code_files(root)
    code_hashes = [
        {"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in code_files
    ]
    input_hashes = hash_paths(root, input_files)
    config_hashes = hash_paths(root, config_files)
    return {
        "schema_version": "temporal_sna_research_provenance_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "project_root_name": root.name,
        "git_revision": _git_revision(root),
        "runtime": {
            "python_version": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "package_versions": {name: _version(name) for name in ("numpy", "pandas", "scikit-learn", "networkx", "torch", "pytest")},
        },
        "frozen_baseline": {
            "manifest_path": str(baseline.relative_to(root)) if baseline.is_file() else None,
            "manifest_sha256": baseline_hash,
            "declared_hash_count": baseline_entries,
            "expected_hash_count": 61,
            "interpretation": "A separate baseline verification is required; hashing the manifest alone does not prove the files match it.",
        },
        "code_snapshot": {"file_count": len(code_hashes), "files": code_hashes},
        "input_files": input_hashes,
        "config_files": config_hashes,
        "seed_roster": [int(s) for s in seed_roster],
        "declared_splits": declared_splits or {},
        "declared_command": list(declared_command),
        "declared_claims": claims or {},
        "output_dir": str(Path(output_dir).expanduser().resolve()) if output_dir else None,
        "scientific_status": "PROVENANCE_ONLY_NOT_SCIENTIFIC_VALIDATION",
        "limitations": [
            "Hashes establish byte identity, not that data or labels are independent or have never been inspected.",
            "Declared split metadata are operator-supplied and must be checked against the actual evaluation artifacts.",
            "Environment package versions are recorded only for installed packages among the selected list.",
            "Credentials and hidden environment variables are intentionally not collected.",
        ],
    }

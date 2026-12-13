"""One-shot confirmatory protocol freeze/consume utilities.

A file hash cannot prove that a dataset or temporal partition was never inspected.
The human attestation is therefore recorded explicitly, and consumption is atomic
and irreversible even if model execution subsequently fails.
"""
from __future__ import annotations
import hashlib, json, os, tempfile
from pathlib import Path
from typing import Any

CODE_ROOTS = ("app", "experiments", "scripts")
CODE_SKIP_DIRS = {
    "__pycache__", ".pytest_cache", "venv", ".venv", "env", "node_modules",
    "results", "research_runs", "data", "dist", "build",
}

def project_code_paths(root: str | Path) -> list[str]:
    """Enumerate production Python code in scope for a confirmatory lock.

    The exact file roster is frozen as well as each file hash, so adding or
    removing a model/script after protocol freeze invalidates the lock.
    """
    root = Path(root).resolve()
    paths = set()
    entry = root / "research.py"
    if entry.is_file():
        paths.add(entry.relative_to(root).as_posix())
    for dirname in CODE_ROOTS:
        directory = root / dirname
        if not directory.is_dir():
            continue
        for path in directory.rglob("*.py"):
            rel = path.relative_to(root)
            if any(part in CODE_SKIP_DIRS or part.startswith(".patch_") for part in rel.parts):
                continue
            if path.is_file():
                paths.add(rel.as_posix())
    return sorted(paths)


def sha256_file(path: str | Path) -> str:
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def canonical_hash(value: Any) -> str:
    raw=json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,default=str).encode()
    return hashlib.sha256(raw).hexdigest()

def atomic_json(path: str | Path, value: dict[str, Any]) -> None:
    p=Path(path).resolve(); p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=p.name+".",suffix=".tmp",dir=str(p.parent))
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(value,f,indent=2,sort_keys=True,allow_nan=False,default=str); f.write("\n"); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,p)
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise

def project_paths(root: str | Path, config_path: str | Path, overlays: list[str | Path]) -> list[Path]:
    root=Path(root).resolve()
    paths=[Path(config_path).resolve()]
    for ov in overlays: paths.append(Path(ov).resolve())
    # ResearchOrchestrator.load_config uses the base_config path in the YAML.
    import yaml
    cfg=yaml.safe_load(paths[0].read_text(encoding="utf-8")) or {}
    base=Path(cfg.get("base_config","app/config/settings.yaml"))
    if not base.is_absolute(): base=(root/base).resolve()
    if base.exists() and base not in paths: paths.append(base)
    for p in paths:
        if not p.is_file(): raise FileNotFoundError(f"Configuration input is missing: {p}")
    return paths

def protocol_projection(config: dict[str, Any], dataset_file: Path, adapter: str, attested: bool) -> dict[str, Any]:
    from copy import deepcopy
    cfg=deepcopy(config)
    cfg.setdefault("dataset", {})["file_path"]=str(dataset_file.resolve())
    cfg["dataset"]["adapter"]=str(adapter)
    cfg.setdefault("run", {})["artifact_root"]="<LOCKED_OUTPUT_ROOT>"
    cfg["run"]["run_id"]="<LOCKED_ONE_SHOT_RUN_ID>"
    cfg.setdefault("ai_twin", {})["confirmatory_unseen_holdout"]=bool(attested)
    # Hash all effective model/evaluation settings, not only the visible YAML file.
    return cfg

def build_lock(root: str | Path, config_path: str | Path, overlays: list[str | Path], dataset_file: str | Path, adapter: str, confirm_unseen: bool) -> dict[str, Any]:
    from app.research.orchestrator import ResearchOrchestrator
    root=Path(root).resolve(); dataset=Path(dataset_file).expanduser().resolve()
    if not dataset.is_file() or dataset.stat().st_size <= 0: raise FileNotFoundError(f"Dataset file is missing/empty: {dataset}")
    config_inputs=project_paths(root,config_path,overlays)
    cfg=ResearchOrchestrator.load_config(config_inputs[0],[Path(x).resolve() for x in overlays])
    selected_adapter=str(adapter or cfg.get("dataset",{}).get("adapter",""))
    if not selected_adapter: raise ValueError("Dataset adapter must be declared")
    effective=protocol_projection(cfg,dataset,selected_adapter,confirm_unseen)
    code_files=[]
    code_paths=project_code_paths(root)
    if not code_paths: raise RuntimeError("No production Python code files found to freeze")
    for rel in code_paths:
        path=root/rel
        code_files.append({"path":rel,"sha256":sha256_file(path)})
    enabled_models=sorted(name for name,mc in (effective.get("models",{}) or {}).items() if isinstance(mc,dict) and mc.get("enabled",True))
    return {
        "schema_version":"temporal_sna_confirmatory_holdout_v1",
        "status":"FROZEN",
        "one_shot":True,
        "created_by_human_attestation":bool(confirm_unseen),
        "unseen_holdout_attestation":"The operator attests this is an untouched source/temporal holdout, that its evaluation outcomes have not been inspected, and that this protocol will not be retuned after consumption." if confirm_unseen else None,
        "important_limit":"This software cannot prove non-inspection. A hash identifies bytes; it does not prove those bytes or their labels have never been seen.",
        "dataset":{"path":str(dataset),"sha256":sha256_file(dataset),"bytes":dataset.stat().st_size,"adapter":selected_adapter},
        "config_inputs":[{"path":str(p),"sha256":sha256_file(p)} for p in config_inputs],
        "effective_protocol":effective,
        "effective_protocol_sha256":canonical_hash(effective),
        "enabled_model_roster":enabled_models,
        "code_hashes":code_files,
        "frozen_baseline_manifest":{"path":"experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json","sha256":sha256_file(root/"experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json")},
        "threshold_protocol":"No holdout threshold selection; preserve merged config threshold/calibration policy, training/validation split, seeds and model roster exactly.",
        "consumption":{"started_at":None,"finished_at":None,"run_dir":None,"summary_sha256":None,"failure":None},
    }

def verify_lock(root: str | Path, lock: dict[str, Any], config_path: str | Path, overlays: list[str | Path], dataset_file: str | Path, output_root: str | Path) -> dict[str, Any]:
    from app.research.orchestrator import ResearchOrchestrator
    root=Path(root).resolve(); dataset=Path(dataset_file).expanduser().resolve()
    if lock.get("status") != "FROZEN": raise RuntimeError(f"One-shot lock is not fresh: status={lock.get('status')!r}. Reuse is forbidden.")
    if not lock.get("one_shot") or not lock.get("created_by_human_attestation"):
        raise RuntimeError("Lock lacks one-shot unseen-holdout attestation")
    expected=lock.get("dataset",{})
    if str(dataset)!=str(Path(expected.get("path",""))): raise RuntimeError("Dataset path differs from the frozen lock")
    if not dataset.is_file() or sha256_file(dataset)!=expected.get("sha256"): raise RuntimeError("Dataset hash differs from the frozen lock")
    inputs=project_paths(root,config_path,overlays)
    curr={str(p):sha256_file(p) for p in inputs}
    locked={item["path"]:item["sha256"] for item in lock.get("config_inputs",[])}
    if curr!=locked: raise RuntimeError("One or more config/overlay/base settings files changed after protocol freeze")
    code=[]
    locked_code_paths=[str(item.get("path")) for item in lock.get("code_hashes",[])]
    current_code_paths=project_code_paths(root)
    if locked_code_paths != current_code_paths:
        raise RuntimeError("Production Python code roster changed after protocol freeze (file added/removed/renamed)")
    for item in lock.get("code_hashes",[]):
        p=root/item["path"]
        if not p.is_file() or sha256_file(p)!=item["sha256"]: raise RuntimeError(f"Frozen code hash mismatch: {item['path']}")
        code.append(item)
    cfg=ResearchOrchestrator.load_config(Path(config_path).resolve(),[Path(x).resolve() for x in overlays])
    projected=protocol_projection(cfg,dataset,str(expected.get("adapter")),True)
    if canonical_hash(projected)!=lock.get("effective_protocol_sha256"):
        raise RuntimeError("Effective model/split/threshold protocol differs from the frozen protocol")
    manifest=root/"experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json"
    if not manifest.is_file() or sha256_file(manifest)!=(lock.get("frozen_baseline_manifest") or {}).get("sha256"):
        raise RuntimeError("Frozen-baseline manifest changed since the protocol was frozen")
    return projected

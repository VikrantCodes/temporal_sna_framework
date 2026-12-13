#!/usr/bin/env python3
"""Build a deterministic source-only release ZIP and SHA256 sidecar.

This bundles source reproducibly; it does not pin an OS/Python/runtime image and
therefore is not a guarantee of bitwise-identical scientific results by itself.
"""
from __future__ import annotations
import argparse, hashlib, json, os, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXCLUDED_DIRS={".git","venv",".venv","env","__pycache__",".pytest_cache","research_runs","data",".patch_staging",".patch_build","node_modules","dist","build"}
EXCLUDED_SUFFIXES={".pyc",".pyo",".log",".sqlite",".db",".db-wal",".db-shm"}

def sha(b): return hashlib.sha256(b).hexdigest()
def files(excluded_output_dir: Path, excluded_files: set[Path]):
 excluded_output_dir=excluded_output_dir.resolve()
 excluded_files={x.resolve() for x in excluded_files}
 for p in sorted(ROOT.rglob("*")):
  if not p.is_file(): continue
  resolved=p.resolve()
  if resolved in excluded_files: continue
  if excluded_output_dir != ROOT and (resolved == excluded_output_dir or excluded_output_dir in resolved.parents): continue
  rel=p.relative_to(ROOT)
  if any(part in EXCLUDED_DIRS or part.startswith(".patch_") for part in rel.parts): continue
  if p.suffix.lower() in EXCLUDED_SUFFIXES or p.name==".DS_Store": continue
  if rel.parts[0] in {".idea",".vscode"}: continue
  if p.name.startswith("research_agentic_validation") and p.suffix==".log": continue
  yield p,rel.as_posix()

def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--output-dir",default="release_artifacts"); ap.add_argument("--name",default="temporal_sna_framework_source_release.zip"); a=ap.parse_args()
 out=Path(a.output_dir).expanduser().resolve(); out.mkdir(parents=True,exist_ok=True); target=out/a.name
 sidecar=target.with_suffix(target.suffix+".sha256")
 items=list(files(out, {target, sidecar}))
 payload={rel:p.read_bytes() for p,rel in items}
 manifest={"schema_version":"temporal_sna_source_release_v1","release_kind":"deterministic_source_bundle_not_runtime_image","project_root_name":ROOT.name,"file_count":len(payload),"files":[{"path":rel,"bytes":len(payload[rel]),"sha256":sha(payload[rel])} for rel in sorted(payload)],"frozen_baseline_manifest_sha256":sha((ROOT/"experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json").read_bytes()) if (ROOT/"experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json").exists() else None,"reproducibility_note":"ZIP entry order, entry timestamps and permissions are normalized; runtime dependency versions/platform are not vendored or pinned by this archive."}
 payload["RELEASE_MANIFEST.json"]=json.dumps(manifest,sort_keys=True,indent=2,allow_nan=False)+"\n"
 tmp=target.with_suffix(target.suffix+".tmp")
 with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for rel in sorted(payload):
   info=zipfile.ZipInfo(rel,date_time=(1980,1,1,0,0,0)); info.compress_type=zipfile.ZIP_DEFLATED; info.external_attr=0o100644<<16
   z.writestr(info,payload[rel])
 os.replace(tmp,target); digest=sha(target.read_bytes()); sidecar.write_text(f"{digest}  {target.name}\n",encoding="ascii")
 print(json.dumps({"archive":str(target),"sha256":digest,"file_count":manifest["file_count"],"release_kind":manifest["release_kind"]},indent=2))
if __name__=="__main__": main()

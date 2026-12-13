#!/usr/bin/env python3
"""Source-coverage audit; explicitly not a scientific-performance gate."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.models.registry import list_models
from app.models.ml.midas_stream import MIDASEdgeStreamReference
from app.models.gnn.tgat_reference import TGATTemporalReference
from app.models.gnn.dominant_reference import DominantFeatureReconstructionReference
from experiments.severity import SEVERITY_PARAMS
models=list_models()
classes={"ml.midas_edge_stream_reference":MIDASEdgeStreamReference,"gnn.tgat_temporal_reference":TGATTemporalReference,"gnn.dominant_feature_reconstruction_reference":DominantFeatureReconstructionReference}
families={"STAR_PATTERN","BRIDGE_NODE","CASCADE_SHAPE","SOCKPUPPET_CLUSTER"}
report={"registered_model_count":len(models),"reference_models_importable":sorted(classes),"reference_models_missing":[],
        "reference_models_registered_for_suite":sorted(set(classes)&{m["name"] for m in models}),
        "experimental_registration_enabled":os.environ.get("TEMPORAL_SNA_ENABLE_EXPERIMENTAL_MODELS")=="1",
        "structural_injection_families_present":sorted(families&set(SEVERITY_PARAMS)),"structural_injection_families_missing":sorted(families-set(SEVERITY_PARAMS)),
        "status":"PASS" if families<=set(SEVERITY_PARAMS) and len(classes)==3 else "FAIL",
        "scientific_claim":"source availability only; empirical performance, natural-label validity, causality, and production streaming remain unverified"}
out=ROOT/"research_runs"/"audit_reports"/"integrated_gap_closure.json"; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps(report,indent=2)); print(f"Report: {out}")
raise SystemExit(0 if report["status"]=="PASS" else 1)

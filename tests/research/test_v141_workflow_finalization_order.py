from __future__ import annotations
import importlib.util
import json
from pathlib import Path


def _load_recovery_module(project_root: Path):
    path = project_root / "scripts/recover_v6_workflow_finalization.py"
    spec = importlib.util.spec_from_file_location("recover_v6_workflow_finalization", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_workflow_sets_decision_before_overall_status(project_root=None):
    # Test can run in the patch build (env var) or be pointed at a checkout.
    import os
    root = Path(os.environ.get("TEMPORAL_SNA_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
    runner = root / "scripts/run_v6_remaining_workflow.py"
    source = runner.read_text(encoding="utf-8")
    decision_i = source.find("readiness['decision']=('development_workflow_complete_review_required'")
    status_i = source.find("readiness['overall_status']=readiness['decision']", decision_i)
    assert decision_i >= 0, "workflow decision assignment missing"
    assert status_i > decision_i, "overall status must be assigned after decision"
    assert "if postflight.get('status')!='passed' else readiness['decision']" not in source[:decision_i], "pre-decision KeyError regression detected"
    assert "'full_uncapped_development_run':args.max_windows is None" in source
    assert "(not args.skip_pipeline_observer)" in source
    assert "(not args.skip_topology_twin)" in source
    assert "(not args.skip_agentic_pilot)" in source
    assert "(not args.skip_release_build)" in source
    assert "(not args.skip_cascade_simulation)" in source
    assert "('passed','complete','complete_descriptive','completed','failed_value_mismatch','failed_window_id_mismatch')" in source


def test_recovery_inventory_does_not_claim_authoritative_readiness(tmp_path):
    import os
    source_project_root = Path(os.environ.get("TEMPORAL_SNA_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
    project_root = tmp_path / "fake_project"
    (project_root / "research_runs").mkdir(parents=True)
    manifest_path = project_root / "experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps({"hashes_sha256": {f"frozen/{i}.txt": "0" * 64 for i in range(61)}}))
    root = project_root / "research_runs" / "v6_remaining_workflow_test"
    (root / "preflight").mkdir(parents=True)
    (root / "postflight").mkdir()
    (root / "audits").mkdir()
    (root / "conditions/volume_changing").mkdir(parents=True)
    (root / "conditions/volume_preserved").mkdir(parents=True)
    (root / "confirmatory_protocol_draft.json").write_text(json.dumps({"status":"DRAFT_NOT_FROZEN", "holdout_accessed":False}))
    (root / "preflight/cli_arguments.json").write_text(json.dumps({"holdout_touched":False}))
    (root / "preflight/dataset_provenance.json").write_text(json.dumps({"sha256":"abc", "native_anomaly_labels_available":False}))
    (root / "preflight/frozen_baseline_integrity.json").write_text(json.dumps({"status":"passed"}))
    (root / "postflight/frozen_baseline_integrity.json").write_text(json.dumps({"status":"passed"}))
    mod = _load_recovery_module(source_project_root)
    report = mod.build_recovery_report(root, project_root)
    assert report["status"] == "RECOVERED_ARTIFACT_INVENTORY_REVIEW_REQUIRED"
    assert report["authoritative_readiness_reconstructed"] is False
    assert report["confirmatory_holdout_touched"] is False
    assert report["evidence_checks"]["manual_browser_acceptance_completed"] is False
    assert report["required_integrity_checks_pass"] is False

from __future__ import annotations
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "audit_research_gap_closure.py"
SPEC = importlib.util.spec_from_file_location("research_gap_closure_under_test", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_gap_audit_does_not_equate_elliptic_labels_with_social_anomaly_labels(tmp_path: Path):
    (tmp_path / "pytest.ini").write_text("[pytest]\nnorecursedirs = backups .patch_staging\n", encoding="utf-8")
    elliptic_report = tmp_path / "elliptic.json"
    elliptic_report.write_text(json.dumps({
        "status": "COMPLETED_NOT_AUTOMATICALLY_ACCEPTED",
        "native_labels_available": True,
        "models": {"baseline": {"roc_auc": 0.7}},
    }), encoding="utf-8")
    report = MODULE.build_report(tmp_path, None, elliptic_report)
    assert report["gates"]["cross_domain_native_label_graph_validation"]["status"] == "RESULTS_AVAILABLE_REVIEW_REQUIRED"
    assert report["gates"]["natural_social_network_anomaly_labels"]["status"] == "BLOCKED_DATA"
    assert report["gates"]["generic_learned_risk"]["status"] == "BLOCKED_INDEPENDENT_RISK_IMPACT_LABELS_REQUIRED"
    assert report["status"] == "SCIENTIFICALLY_INCOMPLETE_BLOCKED"


def test_gap_audit_marks_backup_collection_config():
    pytest_config = ROOT / "pytest.ini"
    assert pytest_config.is_file()
    assert "backups" in pytest_config.read_text(encoding="utf-8").lower()

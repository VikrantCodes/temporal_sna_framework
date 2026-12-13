from pathlib import Path
import json

from scripts.run_dual_society_observatory import _source_dataset_sha256
from scripts.audit_dual_society_observatory import _annotation_case_alignment_errors


def test_local_file_sha256_is_used_for_paired_source_integrity():
    run = {"source_dataset": {"file_sha256": "same-local-dataset-hash"}}
    assert _source_dataset_sha256(run) == "same-local-dataset-hash"


def test_source_hash_precedence_and_missing_hash_handling():
    assert _source_dataset_sha256({"source_dataset": {
        "sha256": "canonical", "file_sha256": "file", "capture_sha256": "capture"
    }}) == "canonical"
    assert _source_dataset_sha256({"source_dataset": {
        "file_sha256": "file", "capture_sha256": "capture"
    }}) == "file"
    assert _source_dataset_sha256({"source_dataset": {"capture_sha256": "capture"}}) == "capture"
    assert _source_dataset_sha256({"source_dataset": {}}) is None


def test_blinded_template_aligns_by_opaque_review_case_id():
    frame = [
        {"society": "human", "window_id": "3", "sampled_for_review": "True", "review_case_id": "CASE_H"},
        {"society": "ai", "window_id": "3", "sampled_for_review": "True", "review_case_id": "CASE_A"},
        {"society": "human", "window_id": "4", "sampled_for_review": "False", "review_case_id": ""},
    ]
    # Reviewer/merged template correctly has no society or window_id columns.
    template = [{"review_case_id": "CASE_A"}, {"review_case_id": "CASE_H"}]
    assert _annotation_case_alignment_errors(frame, template) == []


def test_blinded_template_reports_missing_duplicate_or_mismatched_case_ids():
    frame = [
        {"sampled_for_review": "true", "review_case_id": "CASE_1"},
        {"sampled_for_review": "true", "review_case_id": "CASE_1"},
        {"sampled_for_review": "true", "review_case_id": ""},
    ]
    template = [{"review_case_id": "CASE_OTHER"}, {"review_case_id": "CASE_OTHER"}, {"review_case_id": ""}]
    errors = _annotation_case_alignment_errors(frame, template)
    assert any("blank review_case_id" in error for error in errors)
    assert any("duplicate review_case_id" in error for error in errors)
    assert any("do not match" in error for error in errors)


def test_local_file_paired_run_reports_matching_source_hashes(tmp_path, capsys):
    """Exercise the actual compare-mode output, not only the checksum helper."""
    from scripts.run_dual_society_observatory import main

    source = tmp_path / "human.txt"
    origin = 1_700_000_000
    lines = []
    for window in range(16):
        lines.append(f"u{window % 7} u{(window + 1) % 7} {origin + window * 3600 + 30}")
        lines.append(f"u{(window + 1) % 7} u{(window + 2) % 7} {origin + window * 3600 + 60}")
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = tmp_path / "runs"
    config = Path("config/research_dual_society_observatory.yaml").resolve()

    code = main([
        "--config", str(config), "--human-data", str(source), "--format", "snap",
        "--output-root", str(output), "--window-minutes", "60", "--agents", "8",
        "--events-per-window", "8", "--max-spawned-agents", "0",
        "--spawn-every-windows", "0", "--seed", "99", "--injections-per-family", "1",
        "--warmup-windows", "5", "--bootstrap-samples", "100",
        "--annotation-sample-size", "4", "--conditioning-mode", "compare", "--no-lm-studio",
    ])
    assert code == 0
    capsys.readouterr()
    report_path = output / "condition_arm_comparison.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["source_dataset_hashes_match"] is True
    assert report["controlled_injection_schedule_identical"] is True
    assert report["status"] == "COMPLETED_REVIEW_REQUIRED"
    assert report["confirmatory_holdout_touched"] is False

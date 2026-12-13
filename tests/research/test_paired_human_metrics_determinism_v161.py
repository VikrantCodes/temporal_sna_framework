from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from app.dual_society.ingest import load_human_events
from scripts.run_dual_society_observatory import main


def _write_tied_timestamp_snap(path: Path, windows: int = 16) -> Path:
    origin = (1_700_000_000 // 3600) * 3600
    with path.open("w", encoding="utf-8") as handle:
        for window in range(windows):
            timestamp = origin + window * 3600 + 30
            for index in range(8):
                source = f"user_{(window + index) % 19}"
                target = f"user_{(window + index + 1 + (index % 3)) % 19}"
                if source == target:
                    target = f"user_{(window + index + 2) % 19}"
                handle.write(f"{source} {target} {timestamp} reply\n")
    return path


def _read_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_loader_same_explicit_salt_produces_stable_pseudonyms_and_event_ids(tmp_path):
    source = _write_tied_timestamp_snap(tmp_path / "tied_snap.txt", windows=12)
    salt = b"paired-comparison-test-salt-v1".ljust(32, b"x")
    first, first_meta = load_human_events(source, fmt="snap", timestamp_unit="s", pseudonym_salt=salt)
    second, second_meta = load_human_events(source, fmt="snap", timestamp_unit="s", pseudonym_salt=salt)
    independent, independent_meta = load_human_events(source, fmt="snap", timestamp_unit="s", pseudonym_salt=b"independent-run-salt-v1".ljust(32, b"y"))

    assert [event.event_id for event in first] == [event.event_id for event in second]
    assert [event.source_node for event in first] == [event.source_node for event in second]
    assert [event.event_id for event in first] != [event.event_id for event in independent]
    assert first_meta["file_sha256"] == second_meta["file_sha256"] == independent_meta["file_sha256"]


def test_compare_mode_shares_ephemeral_salt_and_human_metrics_are_identical(tmp_path, capsys):
    source = _write_tied_timestamp_snap(tmp_path / "paired_human.txt", windows=16)
    output = tmp_path / "runs"
    config = Path("config/research_dual_society_observatory.yaml").resolve()

    code = main([
        "--config", str(config), "--human-data", str(source), "--format", "snap",
        "--output-root", str(output), "--window-minutes", "60", "--agents", "8",
        "--events-per-window", "8", "--max-spawned-agents", "0",
        "--spawn-every-windows", "0", "--seed", "17161", "--injections-per-family", "1",
        "--warmup-windows", "5", "--bootstrap-samples", "100",
        "--annotation-sample-size", "4", "--conditioning-mode", "compare", "--no-lm-studio",
        "--no-interaction-type-column", "--no-text-column", "--no-stimulus-id-column", "--no-topic-column",
    ])
    assert code == 0
    capsys.readouterr()
    report_path = output / "condition_arm_comparison.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["source_dataset_hashes_match"] is True
    assert report["controlled_injection_schedule_identical"] is True
    assert report["human_metrics_identical_across_arms"] is True
    assert report["status"] == "COMPLETED_REVIEW_REQUIRED"
    assert report["confirmatory_holdout_touched"] is False

    isolated_dir = Path(report["run_dirs"]["isolated"])
    conditioned_dir = Path(report["run_dirs"]["timeline_conditioned"])
    h0 = _read_csv(isolated_dir / "human_metrics.csv")
    h1 = _read_csv(conditioned_dir / "human_metrics.csv")
    assert len(h0) == len(h1) == 16
    metrics = ["event_count", "active_nodes", "active_edges", "communication_density",
               "communication_reciprocity", "communication_pagerank_gini", "communication_clustering",
               "communication_modularity", "negative_ratio", "sentiment_mean"]
    for row0, row1 in zip(h0, h1):
        assert row0["window_id"] == row1["window_id"]
        for metric in metrics:
            value0 = row0.get(metric, "")
            value1 = row1.get(metric, "")
            if value0 == "" and value1 == "":
                continue
            assert value0 != "" and value1 != ""
            assert math.isclose(float(value0), float(value1), rel_tol=1e-10, abs_tol=1e-12), (row0["window_id"], metric, value0, value1)

    for run_dir in (isolated_dir, conditioned_dir):
        summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
        provenance = summary["source_dataset"]
        assert provenance["pseudonymization_scope"] == "shared_ephemeral_within_paired_comparison"
        assert provenance["pseudonym_salt_persisted"] is False
        assert "pseudonym_salt_value" not in provenance

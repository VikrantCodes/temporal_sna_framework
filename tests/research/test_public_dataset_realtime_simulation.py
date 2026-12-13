from __future__ import annotations

import gzip
import time
from pathlib import Path

import yaml

from app.ingestion.college_msg_adapter import CollegeMsgTemporalAdapter
from scripts.run_public_dataset_realtime_simulation import AcceleratedReplayClock, _default_model_overlays


def test_collegemsg_adapter_preserves_duplicate_rows_with_stable_distinct_event_ids(tmp_path: Path):
    source = tmp_path / "CollegeMsg.txt.gz"
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        stream.write("# comment line\n")
        stream.write("1 2 1200000000\n")
        stream.write("1 2 1200000000\n")
        stream.write("2 3 1200003600\n")
        stream.write("invalid row\n")
    adapter = CollegeMsgTemporalAdapter({"file_path": str(source), "name": "test_collegemsg"})
    adapter.load()
    events = list(adapter.iter_events())
    assert len(events) == 3
    assert events[0].event_id != events[1].event_id
    assert events[0].timestamp <= events[-1].timestamp
    assert events[0].interaction_type == "message"
    assert adapter.stats()["total"] == 3
    assert adapter.stats()["skipped"] == 1
    assert adapter.stats()["native_anomaly_labels_available"] is False


def test_accelerated_clock_is_virtual_and_positive():
    clock = AcceleratedReplayClock(25.0)
    first = clock.time()
    time.sleep(0.01)
    second = clock.time()
    assert second - first >= 0.10
    assert clock.speedup == 25.0


def test_accelerated_clock_rejects_nonpositive_speed():
    try:
        AcceleratedReplayClock(0.0)
    except ValueError as exc:
        assert "speedup" in str(exc)
    else:
        raise AssertionError("nonpositive acceleration must be rejected")


def test_default_overlay_selection_is_only_existing_files():
    assert all(path.is_file() for path in _default_model_overlays())


def test_public_overlay_uses_supported_balanced_benchmark_protocol():
    overlay = Path(__file__).resolve().parents[2] / "research_public_dataset_realtime_overlay.yaml"
    config = yaml.safe_load(overlay.read_text(encoding="utf-8"))
    benchmark = config["benchmark"]
    assert benchmark["protocol"]["name"] == "balanced_all_types_temporal_guard_v2"
    assert set(benchmark["protocol"]["anomaly_families"]) == {
        item["anomaly_type"] for item in yaml.safe_load(
            (Path(__file__).resolve().parents[2] / "app" / "config" / "research.yaml").read_text(encoding="utf-8")
        )["benchmark"]["injection_templates"]
    }


def test_preflight_smoke_mode_is_not_misreported_as_policy_evaluation():
    runner = Path(__file__).resolve().parents[2] / "scripts" / "run_public_dataset_realtime_simulation.py"
    source = runner.read_text(encoding="utf-8")
    assert "smoke_preflight_only_not_policy_evaluated" in source
    assert "if not smoke_preflight:" in source
    assert "Run without --preflight-only" in source


def test_clean_representation_parity_is_wired_into_public_suite():
    runner = Path(__file__).resolve().parents[2] / "scripts" / "run_public_dataset_realtime_simulation.py"
    source = runner.read_text(encoding="utf-8")
    assert "--skip-representation-parity" in source
    assert "from scripts.run_public_representation_parity import run_parity" in source
    assert '"public_representation_parity": parity_report' in source
    assert 'transfer_ok = (source_run_path is None) or transfer_report.get("status") == "COMPLETE_REVIEW_REQUIRED"' in source

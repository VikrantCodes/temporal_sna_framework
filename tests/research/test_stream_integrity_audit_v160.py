import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from scripts.audit_stream_integrity import run_audit


def test_stream_csv_audit_reports_duplicates_order_and_window_counts(tmp_path):
    source = tmp_path / "events.csv"
    pd.DataFrame([
        {"id": "e1", "timestamp": "2026-01-01T01:00:00Z", "source": "a", "target": "b"},
        {"id": "e1", "timestamp": "2026-01-01T01:00:00Z", "source": "a", "target": "b"},
        {"id": "e2", "timestamp": "2026-01-01T00:00:00Z", "source": "b", "target": "c"},
    ]).to_csv(source, index=False)
    out = tmp_path / "audit"
    report = run_audit(SimpleNamespace(
        input=str(source), event_id_column=None, timestamp_column=None,
        source_column=None, target_column=None, window_seconds=3600,
        max_seen_event_ids=100, allowed_lateness_seconds=0.0,
        duplicate_policy="keep", late_policy="keep", output_dir=str(out),
    ))
    assert report["status"] == "PASS_WITH_WARNINGS"
    assert report["derived_counts"]["exact_duplicate_observations"] == 1
    assert report["derived_counts"]["out_of_order_arrivals"] == 1
    assert (out / "stream_window_occupancy.csv").is_file()
    saved = json.loads((out / "stream_input_integrity_report.json").read_text())
    assert saved["source_sha256"] == report["source_sha256"]

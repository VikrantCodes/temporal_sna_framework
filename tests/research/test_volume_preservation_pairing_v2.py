from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.core.schema import CanonicalEvent
from experiments.realistic_injector import RealisticTemporalInjector
from experiments.injector import InjectionRecord
from scripts.audit_paired_model_suites import audit_paired_suites


def event(event_id: str, ts: datetime, *, src: str = "u1", tgt: str = "u2", synthetic: bool = False):
    return CanonicalEvent(
        event_id=event_id,
        timestamp=ts,
        source_node=src,
        target_node=tgt,
        interaction_type="mention",
        metadata={"synthetic": synthetic},
    )


def _record(anchor: datetime, *, start=0, end=1, preserve=True) -> InjectionRecord:
    return InjectionRecord(
        injection_id="inj_test", seed=17, anomaly_type="EDGE_BURST", severity="medium",
        mode=None, target_window=start, duration_windows=end - start + 1, persist_windows=0,
        start_window=start, end_window=end,
        start_time=anchor.isoformat(), end_time=(anchor + timedelta(minutes=20)).isoformat(),
        affected_nodes=["u1", "u2"], affected_edges=[("u1", "u2")],
        n_events_injected=0, n_baseline_events_removed=0,
        preserve_volume=preserve, severity_params={},
    )


def test_source_window_budget_caps_both_paired_conditions_deterministically():
    anchor = datetime(2020, 1, 1, tzinfo=timezone.utc)
    injector = RealisticTemporalInjector(window_minutes=10, warmup_windows=0, seed=7)
    injector._stream_anchor = anchor
    injector._window_seconds = 600
    injector._original_events = [
        event(f"base0-{i}", anchor + timedelta(seconds=5 + i)) for i in range(5)
    ] + [
        event(f"base1-{i}", anchor + timedelta(minutes=10, seconds=5 + i)) for i in range(2)
    ]
    proposed = [
        event(f"syn0-{i}", anchor + timedelta(seconds=100 + i), synthetic=True)
        for i in range(9)
    ] + [
        event(f"syn1-{i}", anchor + timedelta(minutes=10, seconds=100 + i), synthetic=True)
        for i in range(4)
    ]

    kept_a, audit_a = injector._cap_additions_by_source_window(proposed, anchor)
    kept_b, audit_b = injector._cap_additions_by_source_window(proposed, anchor)

    assert [e.event_id for e in kept_a] == [e.event_id for e in kept_b]
    assert audit_a == audit_b
    assert audit_a["requested_total"] == 13
    assert audit_a["realized_total"] == 7
    assert audit_a["capped_total"] == 6
    assert [row["realized_synthetic_events"] for row in audit_a["windows"]] == [5, 2]


def test_volume_metric_detects_per_window_shift_even_when_episode_total_matches():
    anchor = datetime(2020, 1, 1, tzinfo=timezone.utc)
    injector = RealisticTemporalInjector(window_minutes=10, warmup_windows=0, seed=7)
    injector._stream_anchor = anchor
    injector._window_seconds = 600
    original = [event(f"w0-{i}", anchor + timedelta(seconds=i + 1)) for i in range(8)]
    original += [event(f"w1-{i}", anchor + timedelta(minutes=10, seconds=i + 1)) for i in range(2)]
    shifted = [event(f"after0-{i}", anchor + timedelta(seconds=i + 1), synthetic=True) for i in range(4)]
    shifted += [event(f"after1-{i}", anchor + timedelta(minutes=10, seconds=i + 1), synthetic=True) for i in range(6)]
    rec = _record(anchor)

    injector._finalize_volume_metrics(original, shifted, [rec])

    assert rec.baseline_events_in_window == rec.final_events_in_window == 10
    assert rec.volume_change_ratio == 2.0
    assert rec.volume_preservation_success is False
    rows = rec.severity_params["per_window_volume_audit"]
    assert rows[0]["delta"] == -4
    assert rows[1]["delta"] == 4
    assert rec.severity_params["observed_window_net_change"] == 0


def test_volume_metric_passes_only_when_every_canonical_window_matches():
    anchor = datetime(2020, 1, 1, tzinfo=timezone.utc)
    injector = RealisticTemporalInjector(window_minutes=10, warmup_windows=0, seed=7)
    injector._stream_anchor = anchor
    injector._window_seconds = 600
    original = [event(f"w0-{i}", anchor + timedelta(seconds=i + 1)) for i in range(8)]
    original += [event(f"w1-{i}", anchor + timedelta(minutes=10, seconds=i + 1)) for i in range(2)]
    final = [event(f"final0-{i}", anchor + timedelta(seconds=i + 1), synthetic=True) for i in range(8)]
    final += [event(f"final1-{i}", anchor + timedelta(minutes=10, seconds=i + 1), synthetic=True) for i in range(2)]
    rec = _record(anchor)

    injector._finalize_volume_metrics(original, final, [rec])

    assert rec.volume_change_ratio == 0.0
    assert rec.volume_preservation_success is True
    assert [row["delta"] for row in rec.severity_params["per_window_volume_audit"]] == [0, 0]


def _write_run(root: Path, *, preserve: bool, affected_edges: list[list[str]], seed: int = 1701):
    run = root / f"seed_{seed}"
    (run / "benchmark").mkdir(parents=True)
    (run / "evaluation").mkdir()
    (run / "models").mkdir()
    cfg = {
        "run": {"artifact_root": str(root / "different_output_root")},
        "benchmark": {
            "fixed": 1,
            "injection_templates": [{"anomaly_type": "EDGE_BURST", "preserve_volume": preserve}],
        },
        "models": {"ml.example": {"enabled": True}},
    }
    (run / "manifest.json").write_text(json.dumps({"seed": seed, "config": cfg}), encoding="utf-8")
    summary = {"seed": seed, "run_id": f"run_{seed}", "status": "complete", "models": {"ml.example": {"status": "complete"}}}
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    contract = {"overall_status": "complete", "models": {"ml.example": {"enabled": True, "status": "complete"}}}
    (run / "execution_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    record = {
        "injection_id": f"inj_{seed}", "seed": seed, "anomaly_type": "EDGE_BURST",
        "severity": "medium", "mode": None, "target_window": 40, "start_window": 40,
        "end_window": 40, "duration_windows": 1, "persist_windows": 0,
        "partition": "test", "n_events_injected": 5, "n_baseline_events_removed": 0,
        "affected_nodes": ["u1", "u2"], "affected_edges": affected_edges,
        "ground_truth_label": 1, "preserve_volume": preserve,
        "baseline_events_in_window": 100, "final_events_in_window": 100,
        "net_event_change": 0, "volume_change_ratio": 0.0,
        "volume_preservation_success": True,
        "severity_params": {
            "n_events": 5,
            "injector_version": "test",
            "volume_preservation_method": "replacement" if preserve else "not_requested",
            "per_window_volume_audit": [
                {"window_id": 40, "baseline_events": 100, "final_events": 100 if preserve else 105,
                 "delta": 0 if preserve else 5, "relative_change": 0.0 if preserve else 0.05}
            ],
            "observed_window_net_change": 0 if preserve else 5,
        },
    }
    (run / "benchmark" / "injections.json").write_text(json.dumps([record]), encoding="utf-8")
    annotations = [{"window_id": 40, "positive": 1, "anomaly_types": ["EDGE_BURST"], "injection_ids": [f"inj_{seed}"], "partitions": ["test"]}]
    (run / "benchmark" / "window_annotations.json").write_text(json.dumps(annotations), encoding="utf-8")
    with (run / "evaluation" / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "split", "roc_auc", "pr_auc", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerow({"model": "ml.example", "split": "test", "roc_auc": 0.65, "pr_auc": 0.40, "precision": 0.5, "recall": 0.4, "f1": 0.44})
    return run


def test_paired_suite_treats_affected_edges_as_outcome_not_protocol_failure(tmp_path):
    primary_root = tmp_path / "primary"
    preserved_root = tmp_path / "preserved"
    primary_root.mkdir()
    preserved_root.mkdir()
    _write_run(primary_root, preserve=False, affected_edges=[["u1", "u2"], ["u2", "u3"]])
    _write_run(preserved_root, preserve=True, affected_edges=[["u1", "u3"], ["u2", "u3"]])

    result = audit_paired_suites(primary_root, preserved_root, tolerance=0.05)

    assert result["status"] == "PASS"
    assert result["paired_protocol_compatible"] is True
    assert len(result["realized_edge_outcomes"]) == 1
    edge_outcome = result["realized_edge_outcomes"][0]
    assert edge_outcome["edge_realization_differs"] is True
    assert edge_outcome["edge_jaccard"] == 1 / 3
    assert not any("affected_edges" in item for item in result["issues"])

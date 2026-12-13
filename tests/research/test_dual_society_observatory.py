from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import pytest

from app.dual_society.divergence import compute_divergence
from app.dual_society.ingest import load_human_events
from app.dual_society.service import run_observatory
from app.dual_society.simulator import INJECTION_FAMILIES, simulate_ai_society
from app.dual_society.types import Stimulus


def _aligned_base() -> int:
    return (1_700_000_000 // 3600) * 3600


def _write_snap(path: Path, windows: int = 26) -> Path:
    base = _aligned_base()
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# source target timestamp interaction_type\n")
        for w in range(windows):
            start = base + w * 3600
            for j in range(6):
                src = f"student_{(w + j) % 18}"
                dst = f"student_{(w + j + 1 + (j % 3)) % 18}"
                if src == dst:
                    dst = f"student_{(w + j + 2) % 18}"
                handle.write(f"{src} {dst} {start + 60 + j * 30} reply\n")
    return path


def _write_comments_and_stimuli(tmp_path: Path, windows: int = 14) -> tuple[Path, Path]:
    base = _aligned_base()
    comments = tmp_path / "human_comments.csv"
    stimuli = tmp_path / "stimuli.csv"
    with comments.open("w", encoding="utf-8", newline="") as handle:
        fields = ["comment_id", "parent_id", "author_id", "timestamp", "text", "stimulus_id", "topic", "thread_id"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for w in range(windows):
            start = base + w * 3600
            sid = f"stim_{w:03d}"
            topic = "economy" if w % 2 == 0 else "public_health"
            rows = [
                (f"c{w}_0", "", f"human_{w}_a", "The report provides helpful context and good evidence."),
                (f"c{w}_1", f"c{w}_0", f"human_{w}_b", "I am concerned about the risks and possible harm."),
                (f"c{w}_2", f"c{w}_1", f"human_{w}_c", "We should check the evidence before deciding."),
                (f"c{w}_3", f"c{w}_0", f"human_{w}_d", "There may be a problem, but a safer plan could help."),
            ]
            for j, (cid, parent, author, text) in enumerate(rows):
                writer.writerow({"comment_id": cid, "parent_id": parent, "author_id": author,
                                 "timestamp": start + 100 + j * 40, "text": text,
                                 "stimulus_id": sid, "topic": topic, "thread_id": f"thread_{w:03d}"})
    with stimuli.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["timestamp", "stimulus_id", "headline", "topic"])
        writer.writeheader()
        for w in range(windows):
            writer.writerow({"timestamp": base + w * 3600 + 10, "stimulus_id": f"stim_{w:03d}",
                             "headline": f"Local historical headline for window {w}",
                             "topic": "economy" if w % 2 == 0 else "public_health"})
    return comments, stimuli


def test_historical_edge_replay_and_ai_society_are_isolated_and_auditable(tmp_path):
    source = _write_snap(tmp_path / "college_message_fixture.txt", windows=26)
    result = run_observatory(
        human_data=source, fmt="snap", output_root=tmp_path / "runs", window_minutes=60,
        seed=1701, agents=8, max_spawned_agents=2, spawn_every_windows=5,
        injections_per_family=1, bootstrap_samples=100, lm_model=None,
    )
    run_dir = Path(result["run_dir"])
    assert result["counts"]["windows"] == 26
    assert result["counts"]["human_events"] == 26 * 6
    assert result["counts"]["initial_ai_agents"] == 8
    assert set(result["controlled_injection_evaluation"]["per_family"]) == set(INJECTION_FAMILIES)
    assert all(result["controlled_injection_evaluation"]["per_family"][f]["injected_windows"] == 1 for f in INJECTION_FAMILIES)
    assert result["stimulus_provenance"]["alignment_level"] == "historical_activity_only_no_news_headlines"
    assert result["status_summary"]["sentiment_comparison"] == "blocked_not_record_linked"

    for name in ("human_metrics.csv", "ai_metrics.csv", "comparison_metrics.csv", "divergence_events.csv",
                 "controlled_injection_events.csv", "mitigation_counterfactuals.csv", "ai_agent_profiles.csv", "human_cascades.csv",
                 "ai_cascades.csv", "timeline.json", "human_anomaly_annotation_template.csv", "blinded_review_evidence.csv",
                 "annotation_sampling_frame.csv", "stimulus_alignment_audit.csv", "run_summary.json"):
        assert (run_dir / name).is_file(), name
    timeline = json.loads((run_dir / "timeline.json").read_text(encoding="utf-8"))
    assert len(timeline) == 26
    assert all(row["human"]["negative_ratio"] is None and row["ai"]["negative_ratio"] is None for row in timeline), \
        "unlinked sentiment must not be shown as a paired human-vs-AI comparison"
    with (run_dir / "human_anomaly_annotation_template.csv").open(encoding="utf-8", newline="") as handle:
        reviewer_rows = list(csv.DictReader(handle))
    with (run_dir / "blinded_review_evidence.csv").open(encoding="utf-8", newline="") as handle:
        evidence_rows = list(csv.DictReader(handle))
    with (run_dir / "annotation_sampling_frame.csv").open(encoding="utf-8", newline="") as handle:
        analyst_frame = list(csv.DictReader(handle))
    assert len(reviewer_rows) == 2 * result["annotation_protocol"]["selected_window_count"]
    assert evidence_rows
    forbidden = {"internal_signal_flag", "cross_society_divergence_flag", "controlled_injection_window_label",
                 "injection_family", "flagged", "score", "controlled_window_label"}
    assert not forbidden.intersection(reviewer_rows[0])
    assert not forbidden.intersection(evidence_rows[0])
    assert {"internal_signal_flag", "cross_society_divergence_flag", "controlled_injection_window_label", "injection_family"}.issubset(set(analyst_frame[0]))
    assert all((row["reviewer_1_label"] == "" and row["reviewer_2_label"] == "" and row["adjudicated_label"] == "") for row in reviewer_rows)
    human_case_ids={row["review_case_id"] for row in analyst_frame if row["society"]=="human" and row["sampled_for_review"].lower()=="true"}
    assert all(not row["content"] for row in evidence_rows if row["review_case_id"] in human_case_ids)
    assert "society" not in reviewer_rows[0] and "window_id" not in reviewer_rows[0]
    assert "society" not in evidence_rows[0] and "window_id" not in evidence_rows[0]
    assert (run_dir / "reviewer_1_packet.csv").is_file() and (run_dir / "reviewer_2_packet.csv").is_file()
    assert result["annotation_protocol"]["raw_human_text_exported_to_review_packet"] is False
    with (run_dir / "ai_agent_profiles.csv").open(encoding="utf-8", newline="") as handle:
        profiles = list(csv.DictReader(handle))
    assert len(profiles) == result["counts"]["final_ai_agents"]
    assert all(row["agent_id"].startswith("ai_") for row in profiles)

    con = sqlite3.connect(run_dir / "dual_society.sqlite3")
    try:
        assert con.execute("PRAGMA foreign_key_check").fetchall() == []
        assert con.execute("SELECT COUNT(*) FROM nodes WHERE society='human' AND node_id LIKE 'human_%'").fetchone()[0] > 0
        assert con.execute("SELECT COUNT(*) FROM nodes WHERE society='ai' AND node_id LIKE 'ai_%'").fetchone()[0] > 0
        assert con.execute("SELECT COUNT(*) FROM events WHERE society='human' AND content IS NOT NULL").fetchone()[0] == 0
        broken = con.execute("""SELECT COUNT(*) FROM events e
            LEFT JOIN nodes s ON s.society=e.society AND s.node_id=e.source_node
            LEFT JOIN nodes t ON t.society=e.society AND t.node_id=e.target_node
            WHERE s.node_id IS NULL OR (e.target_node IS NOT NULL AND t.node_id IS NULL)""").fetchone()[0]
        assert broken == 0
    finally:
        con.close()

    with (run_dir / "controlled_injection_events.csv").open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    assert {r["family"] for r in records} == set(INJECTION_FAMILIES)
    assert all(r["label_scope"] == "generator-known synthetic structural pattern only" for r in records)


def test_blinded_annotation_sample_is_deterministic_and_separate_from_analyst_labels(tmp_path):
    source = _write_snap(tmp_path / "college_message_fixture.txt", windows=26)
    result = run_observatory(
        human_data=source, fmt="snap", output_root=tmp_path / "runs", window_minutes=60,
        seed=333, agents=8, max_spawned_agents=1, spawn_every_windows=8,
        injections_per_family=1, bootstrap_samples=100, annotation_sample_size=7, lm_model=None,
    )
    run_dir = Path(result["run_dir"])
    template = list(csv.DictReader((run_dir / "human_anomaly_annotation_template.csv").open(encoding="utf-8", newline="")))
    evidence = list(csv.DictReader((run_dir / "blinded_review_evidence.csv").open(encoding="utf-8", newline="")))
    analyst = list(csv.DictReader((run_dir / "annotation_sampling_frame.csv").open(encoding="utf-8", newline="")))
    assert result["annotation_protocol"]["selected_window_count"] == 7
    assert len(template) == 14
    assert {row["review_case_id"] for row in template} == {row["review_case_id"] for row in analyst if row["sampled_for_review"].lower() == "true"}
    assert len({row["review_case_id"] for row in template}) == 14
    assert "society" not in template[0] and "window_id" not in template[0]
    assert "society" not in evidence[0] and "window_id" not in evidence[0]
    assert (run_dir / "reviewer_1_packet.csv").is_file() and (run_dir / "reviewer_2_packet.csv").is_file()
    assert evidence and all(row["review_case_id"] for row in evidence)
    assert not ({"injection_family", "controlled_window_label", "flagged", "score"} & set(evidence[0]))
    assert result["annotation_protocol"]["sampling_strata_are_analyst_only"] is True
    assert not result["annotation_protocol"]["raw_human_text_exported_to_review_packet"]


def test_exact_stimulus_comment_mode_enables_only_scoped_content_comparisons(tmp_path):
    comments, stimuli = _write_comments_and_stimuli(tmp_path, windows=14)
    result = run_observatory(
        human_data=comments, fmt="comments", output_root=tmp_path / "runs", stimuli_file=stimuli,
        window_minutes=60, seed=1801, agents=8, max_spawned_agents=1, spawn_every_windows=6,
        injections_per_family=1, bootstrap_samples=100, lm_model=None, warmup_windows=4,
    )
    run_dir = Path(result["run_dir"])
    assert result["stimulus_provenance"]["alignment_level"] == "record_linked_ids_present_same_window"
    assert len(result["stimulus_provenance"]["same_window_matched_stimulus_windows"]) == 14
    assert result["status_summary"]["sentiment_comparison"] == "available_record_linked_exploratory"
    assert result["status_summary"]["cascade_speed"] in {"available_record_linked_descriptive", "blocked_missing_cascade_times"}
    assert result["paired_statistics"]["negative_ratio"]["matched_window_stimulus_pairs"] == 14
    timeline = json.loads((run_dir / "timeline.json").read_text(encoding="utf-8"))
    assert all(row["human"]["negative_ratio"] is not None and row["ai"]["negative_ratio"] is not None for row in timeline)
    with (run_dir / "paired_stimulus_sentiment.csv").open(encoding="utf-8", newline="") as handle:
        paired = list(csv.DictReader(handle))
    assert len(paired) == 14
    with (run_dir / "human_cascades.csv").open(encoding="utf-8", newline="") as handle:
        cascades = list(csv.DictReader(handle))
    assert cascades, "thread metadata should yield human cascade records"

    con = sqlite3.connect(run_dir / "dual_society.sqlite3")
    try:
        assert con.execute("PRAGMA foreign_key_check").fetchall() == []
        assert con.execute("SELECT COUNT(*) FROM events WHERE society='human' AND content IS NOT NULL").fetchone()[0] == 0
        human_node_ids = [row[0] for row in con.execute("SELECT node_id FROM nodes WHERE society='human'").fetchall()]
        import re
        assert human_node_ids
        assert all(re.fullmatch(r"human_[0-9a-f]{18}", node_id) for node_id in human_node_ids)
        assert not any(re.fullmatch(r"human_\d+_[a-z]", node_id) for node_id in human_node_ids)
    finally:
        con.close()


def test_comment_loader_preserves_thread_lineage_in_pseudonymized_metadata(tmp_path):
    comments, _ = _write_comments_and_stimuli(tmp_path, windows=4)
    events, provenance = load_human_events(comments, fmt="comments", timestamp_unit="auto", store_text=False)
    assert len(events) == 16
    assert provenance["source_identifier_pseudonymized"] is True
    assert all(e.source_node.startswith("human_") for e in events)
    assert all(not (e.target_node and not e.target_node.startswith("human_")) for e in events)
    assert all(e.metadata.get("thread_id", "").startswith("human_thread_") for e in events)
    assert all(e.text is None for e in events)
    assert all("human_0_a" not in json.dumps(e.metadata) for e in events)


def test_divergence_uses_only_prior_windows_and_is_never_ground_truth():
    human = []
    ai = []
    for w in range(8):
        human.append({"window_id": w, "communication_reciprocity": 0.2,
                      "communication_pagerank_gini": 0.3, "communication_density": 0.1,
                      "communication_clustering": 0.2, "communication_modularity": 0.1})
        ai.append({"window_id": w, "communication_reciprocity": 0.2 if w < 7 else 0.95,
                   "communication_pagerank_gini": 0.3, "communication_density": 0.1,
                   "communication_clustering": 0.2, "communication_modularity": 0.1})
    comparisons, anomalies = compute_divergence(human, ai, warmup=5, threshold=2.0)
    first_late_row = next(x for x in comparisons if x["window_id"] == 5 and x["metric"] == "communication_reciprocity")
    assert first_late_row["prior_mean"] == pytest.approx(0.0)
    assert not any(x["window_id"] == 0 for x in anomalies)
    assert all(x["label_scope"] == "unsupervised_statistical_signal_not_ground_truth" for x in anomalies)


def test_local_lm_studio_constructor_rejects_remote_and_embedding_models():
    from app.dual_society.simulator import LocalLMStudioText
    with pytest.raises(ValueError, match="local"):
        LocalLMStudioText("https://example.com", "qwen/qwen3-4b-2507")
    with pytest.raises(ValueError, match="embedding"):
        LocalLMStudioText("http://127.0.0.1:1234", "text-embedding-nomic-embed-text-v1.5")


def test_ai_event_budget_is_independent_of_human_volume_and_counterfactuals_are_dual_accounted(tmp_path):
    source = _write_snap(tmp_path / "low_human_volume.txt", windows=26)
    result = run_observatory(
        human_data=source, fmt="snap", output_root=tmp_path / "runs", window_minutes=60,
        seed=2027, agents=8, events_per_window=11, max_spawned_agents=1,
        spawn_every_windows=8, injections_per_family=1, bootstrap_samples=100, lm_model=None, conditioning_mode="isolated",
    )
    run_dir = Path(result["run_dir"])
    ai_rows = list(csv.DictReader((run_dir / "ai_metrics.csv").open(encoding="utf-8", newline="")))
    assert len(ai_rows) == result["counts"]["windows"]
    assert all(int(float(row["ai_events_budgeted_for_window"])) == 11 for row in ai_rows)
    assert all(str(row["human_activity_used_by_ai_policy"]).lower() == "false" for row in ai_rows)
    assert all("human_event_count_context" not in row for row in ai_rows)
    detail = json.loads((run_dir / "counterfactual_dual_accounting_summary.json").read_text(encoding="utf-8"))
    assert detail["n_decisions"] == result["counts"]["counterfactual_actions_evaluated"]
    assert detail["raw_accepted_count"] >= detail["strict_verified_accept_count"]
    assert detail["graph_copy_only"] is True
    assert detail["executed_actions"] == detail["observed_outcomes"] == 0
    report = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert report["configuration"]["events_per_window"] == 11
    assert "human activity counts" in report["lm_studio"]["privacy_contract"]


def test_page_rank_nonconvergence_is_reported_not_crashing_or_fabricated(monkeypatch):
    import networkx as nx
    from app.dual_society.metrics import graph_metrics
    from app.dual_society.types import SocialEvent
    def always_fail(*args, **kwargs):
        raise nx.PowerIterationFailedConvergence(1)
    monkeypatch.setattr(nx, "pagerank", always_fail)
    events = [
        SocialEvent("ai", "e1", 1, 0, "ai_agent_a", "ai_agent_b", "reply"),
        SocialEvent("ai", "e2", 2, 0, "ai_agent_b", "ai_agent_c", "reply"),
        SocialEvent("ai", "e3", 3, 0, "ai_agent_c", "ai_agent_a", "reply"),
    ]
    metrics = graph_metrics(events)
    assert metrics["communication_pagerank_gini"] is None
    assert metrics["pagerank_gini"] is None
    assert metrics["pagerank_compute_status"].startswith("unavailable:")
    assert metrics["communication_pagerank_compute_status"].startswith("unavailable:")


def test_api_mount_exposes_observatory_without_touching_existing_routes():
    from fastapi import FastAPI
    from app.dual_society.api import mount_dual_society_routes
    app = FastAPI()
    app.get("/health")(lambda: {"status": "ok"})
    mount_dual_society_routes(app)
    schema = app.openapi()
    paths = set(schema.get("paths", {}))
    assert "/health" in paths
    assert "/dual-society" in paths
    assert "/api/dual-society/latest" in paths
    assert "/api/dual-society/runs/{run_id}/timeline" in paths

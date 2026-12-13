from __future__ import annotations
import csv, gzip, json, os, threading, time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from app.dual_society.timeline_context import CausalHumanTimeline
from app.dual_society.types import HumanEvent, Stimulus
from app.dual_society.simulator import simulate_ai_society, INJECTION_FAMILIES
from app.dual_society.sources import capture_live_json_endpoint

class _Handler(BaseHTTPRequestHandler):
    calls = 0
    def log_message(self, *args): pass
    def do_GET(self):
        type(self).calls += 1
        body=json.dumps({"events":[
            {"id":"e1","source":"u1","target":"u2","timestamp":1700000000,"interaction_type":"reply"},
            {"id":"e2","source":"u2","target":"u3","timestamp":1700000060,"interaction_type":"reply"},
        ],"next_cursor":"c1" if type(self).calls == 1 else "c1"}).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)

def _human(i, ts, typ="reply", sentiment=-0.5, topic="economy"):
    return HumanEvent(str(i), float(ts), f"human_{i}", f"human_{i+1}", typ, None, None, topic, sentiment, i, {})

def _read_csv_test(path):
    with Path(path).open("r",encoding="utf-8-sig",newline="") as h:
        return list(csv.DictReader(h))

def _write_csv_test(path, rows):
    if not rows: return
    with Path(path).open("w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def test_context_is_strictly_past_only_and_contains_aggregates_not_rows():
    timeline=CausalHumanTimeline([_human(1,100),_human(2,200),_human(3,300,typ="interaction")],lookback_seconds=500)
    at_250=timeline.context_at(250)
    assert at_250["human_events_seen_before_timestamp"] == 2
    assert at_250["last_human_event_timestamp_epoch"] == 200
    assert at_250["human_reply_fraction"] == 1.0
    assert at_250["raw_human_text_included"] is False
    assert not any(k in at_250 for k in ("source_node","target_node","event_id","text","events","edges"))
    assert timeline.context_at(200)["human_events_seen_before_timestamp"] == 1  # equal-time event excluded
    assert timeline.audit_timestamp(250)["strictly_past_only"] is True

def test_ai_simulator_has_no_self_loop_and_never_uses_future_stimulus_or_injection_during_warmup():
    starts=[1700000000+i*3600 for i in range(30)]
    stimuli=[Stimulus("late",starts[12]+1800,"Later headline","economy")]
    human=[_human(i,starts[i%20]+100) for i in range(20)]
    provider=CausalHumanTimeline(human,lookback_seconds=3600)
    events,nodes,labels=simulate_ai_society(starts,3600,stimuli,seed=1717,agent_count=12,events_per_window=18,
        max_spawned_agents=2,spawn_every_windows=7,injections_per_family=1,conditioning_mode="timeline_conditioned",
        human_context_provider=provider,warmup_windows=5)
    assert all(not (e.target_node is not None and e.source_node == e.target_node) for e in events)
    assert all(not labels[w]["controlled_window_label"] for w in range(5))
    assert {labels[w]["injection_family"] for w in range(5,30) if labels[w]["controlled_window_label"]} == set(INJECTION_FAMILIES)
    for e in events:
        if e.timestamp_epoch < stimuli[0].timestamp_epoch:
            assert e.stimulus_id is None
        if e.metadata.get("human_context_last_event_epoch") is not None:
            assert e.metadata["human_context_last_event_epoch"] < e.timestamp_epoch
        assert e.metadata.get("human_raw_text_shared") is False
        assert e.metadata.get("human_identity_or_edge_shared") is False
    assert any(e.metadata.get("conditioning_mode")=="timeline_conditioned" for e in events)

def test_isolated_mode_does_not_get_human_context():
    starts=[1700000000+i*3600 for i in range(16)]
    events,nodes,labels=simulate_ai_society(starts,3600,[],seed=1,agent_count=5,events_per_window=5,
        max_spawned_agents=0,spawn_every_windows=0,injections_per_family=0,conditioning_mode="isolated")
    assert all(e.metadata.get("human_context_as_of_timestamp_epoch") is None for e in events)
    assert all(labels[w]["human_activity_used_by_ai_policy"] is False for w in labels)

def test_live_json_capture_polls_deduplicates_and_does_not_log_token(tmp_path, monkeypatch):
    # Make the bounded polling clock deterministic. The old 30 ms real-time test
    # could complete after only one HTTP response on a busy CI host, in which
    # case the correct duplicate count was zero because no duplicate had arrived.
    import app.dual_society.sources as sources_module

    class _DeterministicClock:
        def __init__(self):
            self.now = 0.0
        def monotonic(self):
            value = self.now
            self.now += 0.001
            return value
        def sleep(self, seconds):
            self.now += max(0.0, float(seconds))

    _Handler.calls = 0
    clock = _DeterministicClock()
    monkeypatch.setattr(sources_module, "time", clock)
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setenv("TEST_TOKEN", "example-secret-do-not-log")
        path = tmp_path / "capture.jsonl"
        result = capture_live_json_endpoint(
            f"http://127.0.0.1:{server.server_port}/events",
            path,
            duration_seconds=0.03,
            poll_interval_seconds=0.01,
            max_events=20,
            events_path="events",
            id_field="id",
            token_env="TEST_TOKEN",
        )
        rows = [json.loads(x) for x in path.read_text().splitlines() if x]
        assert _Handler.calls >= 2
        assert len(rows) == 2
        assert result["unique_events_written"] == 2
        assert result["duplicate_records_skipped"] == (_Handler.calls - 1) * 2
        assert result["spool_retained"] is True
        assert "example-secret" not in json.dumps(result)
        assert result["source_type"] == "bounded_http_json_poll_capture_then_timestamp_replay"
    finally:
        server.shutdown()
        th.join(timeout=1)
        server.server_close()

def test_research_adapter_registration_works_without_changing_frozen_factory():
    from app.ingestion import get_adapter
    from app.ingestion.cso_research_adapters import register_research_adapters
    registered=register_research_adapters()
    assert registered["college_msg_public"]=="CollegeMsgResearchAdapter"
    assert registered["generic_tabular"]=="GenericTabularAdapter"

def test_config_is_readable_and_documents_conditioning_control():
    import yaml
    config=yaml.safe_load(Path("config/research_dual_society_observatory.yaml").read_text())
    assert config["ai_society"]["conditioning_mode"]=="compare"
    assert config["ai_society"]["events_per_window"]==80


def test_compare_mode_runs_matched_arms_and_wires_nested_dashboard_paths(tmp_path, monkeypatch, capsys):
    from scripts.run_dual_society_observatory import main
    from app.dual_society.api import _latest_dir, _run_dir
    import yaml
    source=tmp_path/"human.txt"
    origin=1700000000
    lines=[]
    for w in range(16):
        lines.append(f"u{w%7} u{(w+1)%7} {origin+w*3600+30}")
        lines.append(f"u{(w+1)%7} u{(w+2)%7} {origin+w*3600+60}")
    source.write_text("\n".join(lines)+"\n",encoding="utf-8")
    output=tmp_path/"runs"
    code=main([
        "--config",str(Path("config/research_dual_society_observatory.yaml").resolve()),
        "--human-data",str(source),"--format","snap","--output-root",str(output),
        "--window-minutes","60","--agents","8","--events-per-window","8",
        "--max-spawned-agents","0","--spawn-every-windows","0","--seed","99",
        "--injections-per-family","1","--warmup-windows","5","--bootstrap-samples","100",
        "--annotation-sample-size","4","--conditioning-mode","compare","--no-lm-studio"
    ])
    assert code==0
    printed=json.loads(capsys.readouterr().out)
    report_path=output/"condition_arm_comparison.json"
    assert report_path.is_file()
    report=json.loads(report_path.read_text(encoding="utf-8"))
    assert report["n_common_windows"]==16
    assert report["human_metrics_identical_across_arms"] is True
    assert report["controlled_injection_schedule_identical"] is True
    assert report["confirmatory_holdout_touched"] is False
    assert (output/"condition_arm_comparison.csv").is_file()
    assert printed["run_mode"]=="paired_conditioning_comparison"
    monkeypatch.setenv("DUAL_SOCIETY_RUNS_DIR",str(output))
    latest=_latest_dir()
    assert latest is not None and latest.name==printed["arm_results"]["timeline_conditioned"]["run_id"]
    assert _run_dir(latest.name)==latest
    reviewer1=_read_csv_test(latest/"reviewer_1_packet.csv")
    reviewer2=_read_csv_test(latest/"reviewer_2_packet.csv")
    analyst_template=_read_csv_test(latest/"human_anomaly_annotation_template.csv")
    blinded=_read_csv_test(latest/"blinded_review_evidence.csv")
    frame=_read_csv_test(latest/"annotation_sampling_frame.csv")
    assert reviewer1 and reviewer2 and len(reviewer1)==len(reviewer2)==len(analyst_template)
    assert "society" not in reviewer1[0] and "window_id" not in reviewer1[0]
    assert "society" not in blinded[0] and "window_id" not in blinded[0]
    assert all(r["review_case_id"].startswith("CASE_") for r in reviewer1)
    assert all(not any(v and (v.startswith("human_") or v.startswith("ai_agent_")) for v in (r.get("source_actor"),r.get("target_actor"))) for r in blinded)
    assert all("society" in r and "window_id" in r for r in frame)
    for r in reviewer1: r["reviewer_label"]="not_anomaly"
    for r in reviewer2: r["reviewer_label"]="not_anomaly"
    _write_csv_test(latest/"reviewer_1_packet.csv",reviewer1)
    _write_csv_test(latest/"reviewer_2_packet.csv",reviewer2)
    from scripts.merge_dual_society_annotations import main as merge_annotations
    assert merge_annotations(["--reviewer-1",str(latest/"reviewer_1_packet.csv"),"--reviewer-2",str(latest/"reviewer_2_packet.csv"),"--run-dir",str(latest)])==0
    merged=_read_csv_test(latest/"human_anomaly_annotation_template.csv")
    assert all(r["reviewer_1_label"]==r["reviewer_2_label"]=="not_anomaly" for r in merged)
    human_case=next(r["review_case_id"] for r in frame if r["society"]=="human" and r["sampled_for_review"].lower()=="true")
    for row in merged:
        if row["review_case_id"]==human_case:
            row["adjudicated_label"]="anomaly"; row["adjudicator_rationale"]="synthetic test fixture only"
    _write_csv_test(latest/"human_anomaly_annotation_template.csv",merged)
    from scripts.audit_human_anomaly_annotations import main as audit_annotations
    assert audit_annotations(["--annotations",str(latest/"human_anomaly_annotation_template.csv"),"--run-dir",str(latest)])==0
    annotation_audit=json.loads((latest/"human_anomaly_annotation_audit.json").read_text(encoding="utf-8"))
    assert annotation_audit["two_reviewer_overlap"]==len(merged)
    assert annotation_audit["reviewer_raw_agreement"]==1.0
    assert annotation_audit["human_detector_agreement"]["n_adjudicated_human_windows"]==1


def test_interaction_edge_dataset_does_not_invent_reply_semantics():
    timeline=CausalHumanTimeline([_human(1,100,typ="interaction"),_human(2,150,typ="interaction")],lookback_seconds=500)
    context=timeline.context_at(250)
    assert context["reply_semantics_available"] is False
    assert context["human_reply_fraction"] is None

def test_live_human_and_stimulus_feeds_flow_through_compare_cli(tmp_path, capsys):
    from scripts.run_dual_society_observatory import main
    base=(1700000000//3600)*3600
    human_events=[]
    for w in range(16):
        human_events.extend([
            {"id":f"e{w}a","source":f"u{w%7}","target":f"u{(w+1)%7}","timestamp":base+w*3600+60,"interaction_type":"reply","text":"This news is important","stimulus_id":"headline-a","topic":"economy"},
            {"id":f"e{w}b","source":f"u{(w+1)%7}","target":f"u{(w+2)%7}","timestamp":base+w*3600+120,"interaction_type":"reply","text":"I agree with this news","stimulus_id":"headline-a","topic":"economy"},
        ])
    stimuli=[{"stimulus_id":"headline-a","timestamp":base,"headline":"A fictional test headline","topic":"economy"}]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            payload={"events":human_events,"next_cursor":"events-end"} if self.path.startswith("/human") else {"events":stimuli,"next_cursor":"stim-end"}
            raw=json.dumps(payload).encode(); self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(raw))); self.end_headers(); self.wfile.write(raw)
    server=HTTPServer(("127.0.0.1",0),Handler); th=threading.Thread(target=server.serve_forever,daemon=True); th.start()
    try:
        url=f"http://127.0.0.1:{server.server_port}"
        out=tmp_path/"live_compare"
        code=main([
            "--live-endpoint",url+"/human","--live-duration-seconds","0.025","--live-poll-interval-seconds","0.005",
            "--live-events-path","events","--live-id-field","id","--live-timestamp-field","timestamp",
            "--live-stimuli-endpoint",url+"/stimuli","--live-stimuli-duration-seconds","0.025","--live-stimuli-poll-interval-seconds","0.005",
            "--live-stimuli-events-path","events","--live-stimuli-id-field","stimulus_id","--live-stimuli-timestamp-field","timestamp",
            "--live-stimuli-headline-field","headline","--live-stimuli-topic-field","topic",
            "--format","jsonl","--output-root",str(out),"--window-minutes","60","--agents","8","--events-per-window","8",
            "--max-spawned-agents","0","--spawn-every-windows","0","--seed","1818","--injections-per-family","1",
            "--warmup-windows","5","--bootstrap-samples","100","--annotation-sample-size","4","--conditioning-mode","compare","--no-lm-studio"
        ])
        assert code==0
        printed=json.loads(capsys.readouterr().out)
        assert printed["comparison"]["stimulus_alignment_isolated"]=="record_linked_ids_present_same_window"
        assert printed["comparison"]["stimulus_alignment_timeline_conditioned"]=="record_linked_ids_present_same_window"
        assert printed["live_source_capture"]["human_events"]["unique_events_written"]==32
        assert printed["live_source_capture"]["stimuli"]["normalization"]["valid_stimuli"]==1
        assert (out/"condition_arm_comparison.json").is_file()
        assert not list(tmp_path.glob("dual_society_live_*.jsonl"))
    finally:
        server.shutdown(); th.join(timeout=1); server.server_close()


def test_cso_collegemsg_adapter_shim_preserves_preexisting_adapter(tmp_path):
    from app.ingestion import get_adapter
    from app.ingestion.cso_research_adapters import CollegeMsgResearchAdapter, register_research_adapters
    legacy = tmp_path / "college_msg_adapter.py"
    legacy.write_text("class CollegeMsgAdapter:\n    def read(self): return []\n", encoding="utf-8")
    data = tmp_path / "CollegeMsg.txt.gz"
    with gzip.open(data, "wt", encoding="utf-8") as f:
        f.write("# fixture\nu1 u2 1700000000\nu2 u3 1700000060\nu3 u3 1700000120\n")
    registered = register_research_adapters()
    assert registered["college_msg_public"] == "CollegeMsgResearchAdapter"
    adapter = get_adapter("college_msg_public", {"file_path": str(data), "timestamp_unit": "s"})
    rows = list(adapter.iter_events())
    assert len(rows) == 2  # self-loop was rejected by the canonical validator
    assert rows[0].source_node == "u1" and rows[0].target_node == "u2"
    assert rows[0].timestamp.timestamp() == 1700000000
    assert adapter.stats()["skipped"] == 1
    assert issubclass(CollegeMsgResearchAdapter, __import__("app.ingestion.base_adapter", fromlist=["DatasetAdapter"]).DatasetAdapter)


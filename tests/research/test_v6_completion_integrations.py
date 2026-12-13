from __future__ import annotations
import networkx as nx
import pandas as pd
from app.research.v6_completion_audit import audit_injection_records, prediction_error_table, aggregate_seed_metrics, paired_condition_differences
from app.sna.incremental_communities import IncrementalCommunityTracker
from app.sna.leiden_adapter import detect_leiden_communities


def test_injection_record_integrity_duplicate_and_volume():
    rows = [
        {"injection_id":"x","anomaly_type":"STAR_PATTERN","target_window":10,"injection_success":True,"preserve_volume":True,"volume_change_ratio":0.01,"volume_preservation_success":True},
        {"injection_id":"x","anomaly_type":"BRIDGE_NODE","target_window":12,"injection_success":True,"preserve_volume":False},
    ]
    got = audit_injection_records(rows, expected_families=["STAR_PATTERN","BRIDGE_NODE"])
    assert got["duplicate_injection_ids"] == ["x"]
    assert got["records_seen"] == 2
    assert got["status"] == "complete_with_issues"


def test_prediction_error_breakdown():
    df = pd.DataFrame([{"model":"m","seed":1,"split":"test","label":0,"alert":1},{"model":"m","seed":1,"split":"test","label":1,"alert":1},{"model":"m","seed":1,"split":"test","label":0,"alert":0}])
    row = prediction_error_table(df).iloc[0]
    assert row["fp"] == 1 and row["tp"] == 1 and row["tn"] == 1
    assert abs(row["fpr"] - 0.5) < 1e-12


def test_seed_aggregation_uses_seed_means():
    df = pd.DataFrame([{"model":"m","metric":"f1","condition":"a","seed":1,"value":0.2},{"model":"m","metric":"f1","condition":"a","seed":1,"value":0.4},{"model":"m","metric":"f1","condition":"a","seed":2,"value":0.8}])
    row = aggregate_seed_metrics(df).iloc[0]
    assert row["n_seeds"] == 2
    assert abs(row["mean"] - 0.55) < 1e-12


def test_paired_condition_differences_respects_scenario_keys():
    df = pd.DataFrame([{"model":"m","seed":1,"scenario":"s","metric":"f1","condition":"a","value":0.7},{"model":"m","seed":1,"scenario":"s","metric":"f1","condition":"b","value":0.5}])
    row = paired_condition_differences(df,pair_columns=["model","seed","scenario","metric"],condition_column="condition",value_column="value",control_condition="b",comparison_condition="a").iloc[0]
    assert bool(row["pair_complete"]) and abs(row["paired_difference_comparison_minus_control"]-0.2)<1e-12


def test_incremental_community_tracker_reports_periodic_recompute():
    t=IncrementalCommunityTracker(refresh_every=2)
    assert t.update("a","b")["last_status"] in {"not_computed","complete","unavailable_optional_dependency","unavailable"}
    second=t.update("b","c")
    assert second["last_status"] in {"complete","unavailable_optional_dependency","unavailable"}
    assert t.summary()["events_seen"] == 2


def test_leiden_adapter_does_not_mislabel_missing_dependency():
    G=nx.path_graph(4)
    result=detect_leiden_communities(G)
    assert result["algorithm"] in {"leiden","leiden_unavailable"}
    assert result["status"] in {"complete","unavailable_optional_dependency","insufficient_nodes"}

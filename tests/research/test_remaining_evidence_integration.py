from __future__ import annotations
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _risk_manifest(path: Path, target: str = "independently_observed_service_disruption_minutes"):
    payload = {
        "target_name": target,
        "target_definition": "Measured service disruption duration per replay-aligned time window",
        "unit_of_analysis": "temporal_window",
        "source_name": "Independent public incident annotation fixture",
        "source_url_or_citation": "https://example.org/fixture-methodology (unit-test fixture only)",
        "labeling_method": "two independent reviewers with adjudication (unit-test fixture only)",
        "independent_of_model_outputs": True,
        "independent_of_synthetic_injector": True,
        "observed_or_expert_labelled_outcome": True,
        "min_independent_labeled_windows": 10,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_independent_risk_contract_rejects_illicit_licit_labels(tmp_path: Path):
    from app.research.independent_risk_label_contract import validate_independent_risk_label_contract
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"window_id": range(12), "risk_score": np.linspace(0, 1, 12)}).to_csv(labels, index=False)
    manifest = tmp_path / "manifest.json"
    _risk_manifest(manifest, "illicit_vs_licit_transaction_class")
    with pytest.raises(ValueError, match="cannot be declared as a generic risk/impact target"):
        validate_independent_risk_label_contract(labels, manifest)


def test_learned_risk_strict_manifest_gate_returns_pending_without_data():
    from app.research.learned_risk import LearnedRiskExperiment
    frame = pd.DataFrame({"window_id": range(60), "x": np.linspace(0, 1, 60)})
    result = LearnedRiskExperiment({"enabled": True, "require_independent_label_manifest": True, "labels_path": None}).run(
        frame, np.arange(0, 36), np.arange(36, 48), np.arange(48, 60)
    )
    assert result["status"] == "pending_data"
    assert result["reason"] == "risk_labels_path_required"


def test_learned_risk_manifest_is_wired_before_model_fit(tmp_path: Path):
    from app.research.learned_risk import LearnedRiskExperiment
    frame = pd.DataFrame({"window_id": range(60), "x": np.linspace(0, 1, 60), "y": np.cos(np.arange(60) / 4)})
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"window_id": range(60), "risk_score": 0.2 + 0.6 * np.linspace(0, 1, 60)}).to_csv(labels, index=False)
    manifest = tmp_path / "manifest.json"
    _risk_manifest(manifest)
    result = LearnedRiskExperiment({
        "enabled": True, "labels_path": str(labels), "label_manifest_path": str(manifest),
        "require_independent_label_manifest": True, "n_estimators": 20, "random_state": 7,
    }).run(frame, np.arange(0, 36), np.arange(36, 48), np.arange(48, 60))
    assert result["status"] == "complete"
    assert result["independent_label_contract"]["status"] == "CONTRACT_VALID_FOR_RISK_TRAINING"
    assert result["fit_partition"] == "train_only"
    assert result["test_used_for_fit_or_model_selection"] is False


def test_social_account_labels_do_not_claim_temporal_anomaly_labels(tmp_path: Path):
    from app.research.social_bot_label_validation import validate_social_bot_bundle
    data = tmp_path / "mgtab_normalized"; data.mkdir()
    manifest = {
        "dataset_name": "MGTAB-compatible synthetic unit-test fixture",
        "source_url": "https://github.com/GraphDetec/MGTAB (schema fixture, not the real dataset)",
        "license": "CC BY-NC-ND 4.0; unit-test fixture is generated",
        "label_definition": "bot versus human account annotation",
        "split_provenance": "deterministic fixed splits for unit test",
        "positive_label": "bot", "negative_label": "human",
    }
    (data / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = []
    for split, count in (("train", 40), ("validation", 10), ("test", 10)):
        offset = len(rows)
        for j in range(count):
            label = "bot" if j % 2 else "human"
            rows.append({"node_id": f"n{offset+j}", "label": label, "split": split, "feature_a": (1 if label == "bot" else 0) + j / 100, "feature_b": j % 3})
    pd.DataFrame(rows).to_csv(data / "nodes.csv", index=False)
    ids = [r["node_id"] for r in rows]
    pd.DataFrame({"source": ids[:-1], "target": ids[1:]}).to_csv(data / "edges.csv", index=False)
    report = validate_social_bot_bundle(data, tmp_path / "out", seed=13)
    assert report["native_labels_available"] is True
    assert report["unit_of_analysis"] == "account/node"
    assert report["temporal_event_anomaly_labels_available"] is False


def test_temporal_annotation_contract_and_evaluation_are_chronological(tmp_path: Path):
    from app.research.native_temporal_social_evaluation import evaluate_native_temporal_social_scores
    labels_path = tmp_path / "window_labels.csv"
    rows = []
    for wid in range(60):
        split = "train" if wid < 36 else "validation" if wid < 48 else "test"
        label = wid % 2
        rows.append({"window_id": wid, "label": label, "split": split, "window_start": wid * 3600})
    pd.DataFrame(rows).to_csv(labels_path, index=False)
    manifest = tmp_path / "manifest.json"
    payload = {
        "dataset_name": "temporal annotation fixture", "source_url_or_citation": "unit-test annotation protocol",
        "license": "fixture", "target_name": "expert_reviewed_temporal_anomaly",
        "target_definition": "binary independently reviewed anomaly windows", "labeling_method": "two independent annotators with adjudication",
        "annotation_protocol": "independent review of source-window events", "split_provenance": "chronological 60/20/20 windows",
        "unit_of_analysis": "temporal_window", "annotator_count": 2,
        "independent_of_model_outputs": True, "independent_of_synthetic_injector": True,
        "observed_or_expert_labelled_outcome": True,
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    scores_path = tmp_path / "scores.csv"
    pd.DataFrame({"window_id": range(60), "score": [0.9 if r["label"] else 0.1 for r in rows]}).to_csv(scores_path, index=False)
    report = evaluate_native_temporal_social_scores(labels_path, scores_path, manifest, tmp_path / "out")
    assert report["status"] == "RESULTS_AVAILABLE_REVIEW_REQUIRED"
    assert report["test"]["roc_auc"] == 1.0
    assert report["test_used_for_threshold_selection"] is False


def test_synthetic_mitigation_outcomes_use_observables_and_keep_source_graph(tmp_path: Path):
    from app.research.synthetic_mitigation_outcomes import run_synthetic_mitigation_outcome_study
    report = run_synthetic_mitigation_outcome_study(tmp_path, seeds=[1701, 1801, 1901], n_nodes=60)
    assert report["not_observed_real_world_intervention_outcomes"] is True
    assert report["per_seed"][0]["source_graph_mutated"] is False
    assert report["per_seed"][0]["policy_selection_uses_attack_edge_labels"] is False
    actions = {row["action"]: row for row in report["per_seed"][0]["actions"]}
    assert actions["NO_ACTION"]["attack_load_reduction"] == 0.0
    assert actions["ORACLE_REMOVE_INJECTED_ATTACK_EDGES_UPPER_BOUND"]["attack_load_reduction"] == 1.0


def test_elliptic_secondary_huggingface_mirror_is_used_after_primary_sources_fail(tmp_path: Path, monkeypatch):
    script = ROOT / "scripts" / "run_elliptic_temporal_labeled_validation.py"
    spec = importlib.util.spec_from_file_location("elliptic_secondary_mirror_under_test", script)
    module = importlib.util.module_from_spec(spec); assert spec and spec.loader; spec.loader.exec_module(module)
    import urllib.error
    payload = (b"txId,class\n" + b"1,2\n2,1\n3,unknown\n" * 8)
    calls = []
    def fake_download(url, path, timeout=180):
        calls.append(url)
        if url != module.SECONDARY_FALLBACK_DATASET_URLS["classes"]:
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        path.write_bytes(payload)
    monkeypatch.setattr(module, "_stream_download", fake_download)
    dest = tmp_path / "classes.csv"
    assert module.download_elliptic_asset("classes", dest) == module.SECONDARY_FALLBACK_DATASET_URLS["classes"]
    assert dest.read_bytes() == payload
    assert len(calls) == 3


def test_gap_audit_keeps_simulation_separate_from_observed_causal_outcomes(tmp_path: Path):
    script = ROOT / "scripts" / "audit_research_gap_closure.py"
    spec = importlib.util.spec_from_file_location("gap_audit_integration_test", script)
    module = importlib.util.module_from_spec(spec); assert spec and spec.loader; spec.loader.exec_module(module)
    (tmp_path / "pytest.ini").write_text("[pytest]\nnorecursedirs = backups .patch_staging\n", encoding="utf-8")
    sim = tmp_path / "sim.json"
    sim.write_text(json.dumps({"status": "SIMULATED_OUTCOMES_EVALUATED_REVIEW_REQUIRED", "evidence_type": "controlled_synthetic_ground_truth_known", "per_seed": [{"seed": 1}]}), encoding="utf-8")
    report = module.build_report(tmp_path, None, None, mitigation_outcome_report_path=sim)
    assert report["gates"]["synthetic_mitigation_outcome_evaluation"]["status"] == "SIMULATED_OUTCOMES_EVALUATED_REVIEW_REQUIRED"
    assert report["gates"]["real_world_causal_intervention_effectiveness"]["status"] == "BLOCKED_NO_OBSERVED_INTERVENTION_OUTCOMES"
    assert report["all_scientific_gates_complete"] is False


def test_social_bot_preparer_stratifies_and_hashes_ids(tmp_path: Path):
    from scripts.prepare_social_bot_label_bundle import prepare_bundle
    from app.research.social_bot_label_validation import validate_social_bot_bundle
    raw_nodes = tmp_path / "raw_nodes.csv"
    rows = []
    for i in range(80):
        rows.append({"user_id": f"private-like-id-{i}", "bot_flag": "bot" if i % 2 else "human", "followers": (i % 7) * (3 if i % 2 else 1), "statuses": i + 1})
    pd.DataFrame(rows).to_csv(raw_nodes, index=False)
    raw_edges = tmp_path / "raw_edges.csv"
    pd.DataFrame({"src": [f"private-like-id-{i}" for i in range(79)], "dst": [f"private-like-id-{i+1}" for i in range(79)], "relation": ["follow"] * 79}).to_csv(raw_edges, index=False)
    normalized = tmp_path / "normalized"
    manifest = prepare_bundle(raw_nodes, normalized, node_id_col="user_id", label_col="bot_flag", positive_label="bot", negative_label="human", feature_columns=["followers", "statuses"], edges_csv=raw_edges, edge_source_col="src", edge_target_col="dst", seed=23)
    nodes = pd.read_csv(normalized / "nodes.csv")
    assert nodes["node_id"].str.len().eq(24).all()
    assert set(nodes["split"].unique()) == {"train", "validation", "test"}
    assert manifest["temporal_event_anomaly_labels_available"] is False
    report = validate_social_bot_bundle(normalized, tmp_path / "social_result", seed=23)
    assert report["native_labels_available"] is True
    assert report["temporal_event_anomaly_labels_available"] is False

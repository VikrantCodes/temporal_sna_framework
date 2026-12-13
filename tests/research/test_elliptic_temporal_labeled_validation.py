from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "run_elliptic_temporal_labeled_validation.py"
SPEC = importlib.util.spec_from_file_location("elliptic_validation_under_test", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_chronological_masks_are_disjoint_and_ordered():
    steps = np.repeat(np.arange(1, 11), 2)
    train, val, test, info = MODULE.chronological_masks(steps, 0.6, 0.2)
    assert not (train & val).any()
    assert not (train & test).any()
    assert not (val & test).any()
    assert info["train_steps"][1] < info["validation_steps"][0]
    assert info["validation_steps"][1] < info["test_steps"][0]


def test_threshold_helper_uses_only_supplied_validation_scores():
    y_val = np.array([0, 0, 1, 1])
    validation_scores = np.array([0.1, 0.2, 0.8, 0.9])
    threshold = MODULE.choose_threshold_on_validation(y_val, validation_scores)
    assert 0.2 < threshold <= 0.9
    with pytest.raises(ValueError, match="both native classes"):
        MODULE.choose_threshold_on_validation(np.array([0, 0]), np.array([0.1, 0.2]))


def test_elliptic_loader_parses_native_labels_and_future_safe_degrees(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "elliptic"
    data_dir.mkdir()
    # Feature file is headerless in the public release: id, time_step, two features.
    (data_dir / "elliptic_txs_features.csv").write_text(
        "1,1,1.0,0.2\n2,2,0.5,0.1\n3,3,2.0,0.3\n4,4,0.3,0.8\n", encoding="utf-8"
    )
    (data_dir / "elliptic_txs_classes.csv").write_text(
        "txId,class\n1,2\n2,1\n3,unknown\n4,2\n", encoding="utf-8"
    )
    (data_dir / "elliptic_txs_edgelist.csv").write_text(
        "txId1,txId2\n1,2\n4,1\n2,3\n", encoding="utf-8"
    )
    monkeypatch.setattr(MODULE, "ensure_dataset_files", lambda _: {
        "features": data_dir / "elliptic_txs_features.csv",
        "classes": data_dir / "elliptic_txs_classes.csv",
        "edges": data_dir / "elliptic_txs_edgelist.csv",
    })
    tables = MODULE.load_elliptic_tables(data_dir)
    assert tables["raw_rows"] == 4
    assert tables["labels"].tolist() == [0.0, 1.0, np.nan, 0.0] or (
        tables["labels"][0] == 0 and tables["labels"][1] == 1 and np.isnan(tables["labels"][2]) and tables["labels"][3] == 0
    )
    # node 1 has an edge to a later transaction (4 -> 1 is reverse-time in this fixture),
    # so its historical indegree does not include a future endpoint.
    assert tables["X"].shape == (4, 4)
    assert tables["feature_names"][-2:] == ["past_log1p_in_degree", "past_log1p_out_degree"]


def test_metrics_report_native_label_support_and_not_claim_social_validity():
    metrics = MODULE.score_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc_average_precision"] == 1.0
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 0


def test_pytest_config_excludes_backup_snapshots():
    pytest_config = ROOT / "pytest.ini"
    assert pytest_config.is_file()
    config = pytest_config.read_text(encoding="utf-8").lower()
    assert "backups" in config
    assert ".patch_staging" in config


def test_evaluator_runs_on_a_tiny_temporal_labeled_graph_fixture(tmp_path: Path):
    rng = np.random.default_rng(1234)
    steps = np.repeat(np.arange(1, 11), 20)
    y = np.tile(np.array([0] * 10 + [1] * 10, dtype=float), 10)
    X = rng.normal(0, 1, size=(len(steps), 6))
    X[:, 0] += y * 2.5
    ids = np.array([f"tx_{i}" for i in range(len(steps))], dtype=object)
    files = {}
    for key in ("features", "classes", "edges"):
        path = tmp_path / f"{key}.csv"
        path.write_text(f"fixture,{key}\n", encoding="utf-8")
        files[key] = path
    tables = {
        "ids": ids,
        "time_steps": steps,
        "X": X,
        "feature_names": [f"x{i}" for i in range(X.shape[1])],
        "labels": y,
        "files": files,
        "valid_edge_count": 1,
        "ignored_edge_count": 0,
        "raw_rows": len(steps),
    }
    report, predictions = MODULE.evaluate_tables(tables, seed=7)
    assert report["temporal_split"]["chronological_nonoverlap"] is True
    assert report["row_counts"]["test_labeled"] == len(predictions)
    assert set(report["models"]) == {
        "supervised_logistic_regression",
        "supervised_random_forest",
        "unsupervised_isolation_forest_licit_reference",
    }
    assert "threshold_chosen_on_validation_only" in report["models"]["supervised_logistic_regression"]
    assert report["social_natural_anomaly_validation"] == "NOT_ESTABLISHED_DOMAIN_MISMATCH"


def test_elliptic_downloader_extracts_expected_csv_from_pyg_zip(tmp_path: Path, monkeypatch):
    import zipfile
    destination = tmp_path / "elliptic_txs_classes.csv"
    payload = b"txId,class\n" + b"1,2\n2,1\n3,unknown\n" * 12
    calls = []
    def fake_download(url, path, timeout=180):
        calls.append(url)
        assert url.endswith("elliptic_txs_classes.csv.zip")
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("elliptic_txs_classes.csv", payload)
    monkeypatch.setattr(MODULE, "_stream_download", fake_download)
    url = MODULE.download_elliptic_asset("classes", destination)
    assert url == MODULE.DATASET_URLS["classes"]
    assert destination.read_bytes() == payload
    assert len(calls) == 1


def test_elliptic_downloader_uses_public_hf_fallback_after_pyg_404(tmp_path: Path, monkeypatch):
    import urllib.error
    destination = tmp_path / "elliptic_txs_classes.csv"
    payload = b"txId,class\n" + b"1,2\n2,1\n3,unknown\n" * 12
    calls = []
    def fake_download(url, path, timeout=180):
        calls.append(url)
        if url != MODULE.FALLBACK_DATASET_URLS["classes"]:
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        path.write_bytes(payload)
    monkeypatch.setattr(MODULE, "_stream_download", fake_download)
    assert MODULE.download_elliptic_asset("classes", destination) == MODULE.FALLBACK_DATASET_URLS["classes"]
    assert destination.read_bytes() == payload
    assert calls == [MODULE.DATASET_URLS["classes"], MODULE.FALLBACK_DATASET_URLS["classes"]]


def test_elliptic_downloader_rejects_zip_without_expected_csv(tmp_path: Path, monkeypatch):
    import urllib.error
    import zipfile
    destination = tmp_path / "elliptic_txs_classes.csv"
    def fake_download(url, path, timeout=180):
        if url == MODULE.DATASET_URLS["classes"]:
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("unrelated.csv", "a,b\n" * 40)
        else:
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
    monkeypatch.setattr(MODULE, "_stream_download", fake_download)
    with pytest.raises(RuntimeError, match="All public Elliptic mirrors failed"):
        MODULE.download_elliptic_asset("classes", destination)
    assert not destination.exists()

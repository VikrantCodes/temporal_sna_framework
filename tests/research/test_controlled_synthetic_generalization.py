from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_controlled_synthetic_generalization import run_controlled_transfer


def _make_run(run_dir: Path, *, target: bool, seed: int = 1701) -> None:
    (run_dir / "representation").mkdir(parents=True, exist_ok=True)
    (run_dir / "benchmark").mkdir(parents=True, exist_ok=True)
    (run_dir / "evaluation").mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps({"dataset": "snap_collegemsg" if target else "higgs"}), encoding="utf-8")

    n = 60
    idx = np.arange(n)
    labels = np.zeros(n, dtype=int)
    # The target test segment includes both classes; source validation also includes both.
    labels[32:37] = 1
    labels[48:52] = 1
    frame = pd.DataFrame({
        "window_id": idx,
        "start_time": [f"2005-01-{(i % 28) + 1:02d}T00:00:00+00:00" for i in idx],
        "end_time": [f"2005-01-{(i % 28) + 1:02d}T06:00:00+00:00" for i in idx],
        "net_num_nodes": 100 + idx.astype(float) + labels * 500,
        "net_num_edges": 200 + 2 * idx.astype(float) + labels * 1000,
        "delta_density": idx.astype(float) * 0.001 + labels * 0.2,
    })
    frame.to_csv(run_dir / "representation" / "features.csv", index=False)
    annotations = [{"window_id": int(i), "positive": int(labels[i]), "anomaly_types": ["synthetic"] if labels[i] else []} for i in idx]
    (run_dir / "benchmark" / "window_annotations.json").write_text(json.dumps(annotations), encoding="utf-8")
    (run_dir / "evaluation" / "split.json").write_text(json.dumps({
        "train": list(range(0, 30)),
        "validation": list(range(30, 45)),
        "test": list(range(45, 60)),
    }), encoding="utf-8")


def test_controlled_transfer_uses_source_validation_and_target_test_only(tmp_path: Path):
    source = tmp_path / "higgs_source" / "seed_1701"
    _make_run(source, target=False)
    target_suite = tmp_path / "public_target" / "suite_1"
    target = target_suite / "seed_1701"
    _make_run(target, target=True)
    (target_suite / "suite_summary.json").write_text(json.dumps({
        "members": [{"seed": 1701, "run_id": "seed_1701", "status": "complete"}],
        "n_success": 1,
        "n_requested": 1,
    }), encoding="utf-8")

    report = run_controlled_transfer(source, target_suite, n_estimators=30, random_state=42)
    assert report["status"] == "COMPLETE_REVIEW_REQUIRED"
    assert report["source_threshold_tuning_used_target_data"] is False
    assert report["successful_target_seeds"] == 1
    assert report["per_seed"][0]["evaluation"]["target_labels_used_for_tuning"] is False
    assert report["per_seed"][0]["evaluation"]["target_evaluation_metrics"]["n"] == 15
    assert (target_suite / "controlled_synthetic_cross_dataset_generalization.json").is_file()
    assert (target_suite / "controlled_synthetic_cross_dataset_predictions.csv").is_file()

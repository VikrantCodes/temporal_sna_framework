import numpy as np
import pandas as pd
import pytest

from app.research.cross_dataset_evaluation import evaluate_cross_dataset_frames


def test_cross_dataset_uses_source_validation_threshold_only():
    rng = np.random.default_rng(7)
    n_source = 120
    source_x = rng.normal(0, 1, n_source)
    source_y = rng.normal(0, 1, n_source)
    source_label = np.zeros(n_source, dtype=int)
    source_label[100:110] = 1
    source_x[100:110] += 5
    source = pd.DataFrame({"window_id": np.arange(n_source), "f1": source_x, "f2": source_y})
    source_labels = pd.DataFrame({
        "window_id": np.arange(n_source),
        "label": source_label,
        "split": ["train"] * 80 + ["validation"] * 30 + ["test"] * 10,
    })
    # Source validation must contain both labels, so make its positive targets 100:110.
    target_x = rng.normal(0, 1, 60)
    target_y = rng.normal(0, 1, 60)
    target_label = np.zeros(60, dtype=int)
    target_label[50:] = 1
    target_x[50:] += 5
    target = pd.DataFrame({"window_id": np.arange(500, 560), "f1": target_x, "f2": target_y})
    target_labels = pd.DataFrame({"window_id": target.window_id, "label": target_label})
    report, predictions = evaluate_cross_dataset_frames(
        source, source_labels, target, target_labels,
        source_dataset_id="source-A", target_dataset_id="target-B",
        n_estimators=40, random_state=7,
    )
    assert report["status"] == "complete"
    assert report["threshold_selected_on"] == "source_validation_only"
    assert report["target_labels_used_for_tuning"] is False
    assert report["target_evaluation_metrics"]["n"] == 60
    assert len(predictions) == 60


def test_cross_dataset_rejects_same_dataset_and_schema_mismatch():
    source = pd.DataFrame({"window_id": np.arange(40), "f1": np.arange(40, dtype=float)})
    labels = pd.DataFrame({"window_id": np.arange(40), "label": [0] * 20 + [0] * 10 + [1] * 10,
                           "split": ["train"] * 20 + ["validation"] * 20})
    target_labels = pd.DataFrame({"window_id": np.arange(100, 110), "label": [0] * 5 + [1] * 5})
    target = pd.DataFrame({"window_id": np.arange(100, 110), "other": np.arange(10, dtype=float)})
    with pytest.raises(ValueError, match="different"):
        evaluate_cross_dataset_frames(source, labels, source, labels.drop(columns="split"),
                                      source_dataset_id="same", target_dataset_id="same")
    with pytest.raises(ValueError, match="feature schemas differ"):
        evaluate_cross_dataset_frames(source, labels, target, target_labels,
                                      source_dataset_id="source", target_dataset_id="target")


def test_cross_dataset_rejects_non_integer_feature_window_ids():
    source = pd.DataFrame({"window_id": [0, 1, 2.5, 3], "f1": [0.0, 1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="must be integers"):
        from app.research.cross_dataset_evaluation import _numeric_features
        _numeric_features(source, table_name="source")

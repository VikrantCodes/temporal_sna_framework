import json
import numpy as np
import pandas as pd

from app.research.generalization import GeneralizationAudit


class ArtifactRecorder:
    def __init__(self):
        self.json = {}
        self.frames = {}
    def write_json(self, name, value, group=None):
        self.json[name] = value
    def write_dataframe(self, name, frame, group=None):
        self.frames[name] = frame.copy()


def test_generalization_is_not_claimed_from_schema_alone():
    artifacts = ArtifactRecorder()
    result = GeneralizationAudit({"enabled": True}).run([], artifacts)
    assert result["status"] == "awaiting_independent_dataset_and_labels"
    assert result["cross_dataset_metrics"] == "not_claimed"


def test_generalization_runs_source_calibrated_target_evaluation(tmp_path):
    rng = np.random.default_rng(42)
    n_source = 60
    source_x = pd.DataFrame({"window_id": range(n_source), "degree": rng.normal(size=n_source), "density": rng.normal(size=n_source)})
    source_y = pd.DataFrame({
        "window_id": range(n_source),
        "label": [0] * 40 + [0, 0, 0, 0, 0, 1, 1, 1, 1, 1] + [0] * 10,
        "split": ["train"] * 40 + ["validation"] * 20,
    })
    # Separate target dataset with independently provided labels.
    n_target = 30
    target_x = pd.DataFrame({"window_id": range(n_target), "degree": rng.normal(size=n_target), "density": rng.normal(size=n_target)})
    target_y = pd.DataFrame({"window_id": range(n_target), "label": [0] * 20 + [1] * 10})
    files = {}
    for name, frame in (("source_x", source_x), ("source_y", source_y), ("target_x", target_x), ("target_y", target_y)):
        files[name] = tmp_path / f"{name}.csv"
        frame.to_csv(files[name], index=False)

    cfg = {
        "enabled": True,
        "source_features_csv": str(files["source_x"]),
        "source_labels_csv": str(files["source_y"]),
        "target_features_csv": str(files["target_x"]),
        "target_labels_csv": str(files["target_y"]),
        "source_dataset_id": "source_A",
        "target_dataset_id": "target_B",
        "n_estimators": 25,
        "max_false_alarm_rate": 0.30,
    }
    artifacts = ArtifactRecorder()
    result = GeneralizationAudit(cfg).run([], artifacts)
    assert result["status"] == "cross_dataset_evaluation_complete"
    assert result["evaluation"]["target_labels_used_for_tuning"] is False
    assert "cross_dataset_predictions.csv" in artifacts.frames


def test_invalid_generalization_schema_preserves_structured_audit(tmp_path):
    invalid = tmp_path / "invalid.csv"
    pd.DataFrame({"timestamp": [1], "source": ["a"]}).to_csv(invalid, index=False)
    artifacts = ArtifactRecorder()

    result = GeneralizationAudit({"enabled": True}).run([invalid], artifacts)

    assert result["status"] == "schema_error"
    assert result["datasets"][0]["schema_valid"] is False
    assert result["datasets"][0]["missing_required"] == ["target"]
    assert artifacts.json["generalization_audit.json"] == result

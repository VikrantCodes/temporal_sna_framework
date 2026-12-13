import numpy as np
import pytest

from app.research.calibration import select_validation_threshold
from app.research.evaluation import evaluate_anomaly_types
from app.research.agentic import LocalAgenticEvaluator


def test_validation_calibration_uses_validation_only():
    scores = np.array([0.05, 0.10, 0.20, 0.30, 0.75, 0.80, 0.90, 0.95])
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    result = select_validation_threshold(scores, labels)
    assert result.method.startswith("validation_f1")
    assert 0.05 <= result.threshold <= 0.95
    assert result.n_validation == 8


def test_anomaly_type_evaluation():
    scores = np.array([0.1, 0.2, 0.9, 0.8])
    labels = np.array([0, 1, 1, 0])
    types = [[], ["EDGE_BURST"], ["EDGE_BURST"], ["NODE_ACTIVITY_BURST"]]
    rows = evaluate_anomaly_types(scores, labels, types, [0, 1, 2, 3], threshold=0.7)
    names = {r["anomaly_type"] for r in rows}
    assert names == {"EDGE_BURST", "NODE_ACTIVITY_BURST"}


def test_agentic_rejects_non_local_endpoint(tmp_path):
    class DummyArtifacts:
        def write_json(self, *args, **kwargs):
            pass
        def write_dataframe(self, *args, **kwargs):
            pass

    with pytest.raises(ValueError):
        LocalAgenticEvaluator(
            {
                "enabled": True,
                "lm_studio": {
                    "enabled": True,
                    "base_url": "https://example.invalid:1234",
                },
            },
            DummyArtifacts(),
        )

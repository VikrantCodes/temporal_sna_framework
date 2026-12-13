import pandas as pd
import pytest

from app.research.representation_parity import compare_feature_frames


def test_feature_parity_passes_with_stable_window_ids_and_values():
    reference = pd.DataFrame({"window_id": [1, 2], "feature_a": [0.1, 0.2], "feature_b": [3.0, 4.0]})
    candidate = pd.DataFrame({"window_id": [2, 1], "feature_a": [0.2, 0.1], "feature_b": [4.0 + 1e-11, 3.0]})
    report, details = compare_feature_frames(reference, candidate)
    assert report["parity_passed"] is True
    assert report["matched_window_count"] == 2
    assert details.empty


def test_feature_parity_reports_value_mismatch():
    reference = pd.DataFrame({"window_id": [1, 2], "feature_a": [0.1, 0.2]})
    candidate = pd.DataFrame({"window_id": [1, 2], "feature_a": [0.1, 0.8]})
    report, details = compare_feature_frames(reference, candidate)
    assert report["status"] == "failed_value_mismatch"
    assert report["mismatch_cell_count"] == 1
    assert len(details) == 1


def test_feature_parity_fails_on_schema_or_duplicate_ids():
    reference = pd.DataFrame({"window_id": [1, 2], "feature_a": [1, 2]})
    with pytest.raises(ValueError, match="schema mismatch"):
        compare_feature_frames(reference, pd.DataFrame({"window_id": [1, 2], "feature_b": [1, 2]}))
    duplicate = pd.DataFrame({"window_id": [1, 1], "feature_a": [1, 2]})
    with pytest.raises(ValueError, match="duplicate"):
        compare_feature_frames(duplicate, reference)


def test_feature_parity_reports_window_id_mismatch():
    reference = pd.DataFrame({"window_id": [1, 2], "feature_a": [1, 2]})
    candidate = pd.DataFrame({"window_id": [1, 3], "feature_a": [1, 3]})
    report, _ = compare_feature_frames(reference, candidate)
    assert report["status"] == "failed_window_id_mismatch"
    assert report["missing_candidate_count"] == 1
    assert report["extra_candidate_count"] == 1

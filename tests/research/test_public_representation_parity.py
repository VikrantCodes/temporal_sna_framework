from __future__ import annotations

import pandas as pd

from app.research.representation_parity import compare_feature_frames
from scripts.run_public_representation_parity import feature_frame


class _FakeFeature:
    def __init__(self, row):
        self.row = row

    def to_flat_dict(self):
        return self.row


def test_feature_frame_keeps_window_identity_and_temporal_metadata():
    frame = feature_frame([
        _FakeFeature({"window_id": 1, "start_time": "t1", "end_time": "t2", "net_x": 2.0}),
        _FakeFeature({"window_id": 0, "start_time": "t0", "end_time": "t1", "net_x": 1.0}),
    ])
    assert frame["window_id"].tolist() == [0, 1]
    assert frame["net_x"].tolist() == [1.0, 2.0]
    report, details = compare_feature_frames(frame, frame.copy())
    assert report["parity_passed"] is True
    assert details.empty


def test_feature_parity_does_not_hide_numeric_mismatches():
    reference = pd.DataFrame({"window_id": [0, 1], "net_x": [1.0, 2.0]})
    candidate = pd.DataFrame({"window_id": [0, 1], "net_x": [1.0, 2.2]})
    report, details = compare_feature_frames(reference, candidate)
    assert report["parity_passed"] is False
    assert report["mismatch_cell_count"] == 1
    assert len(details) == 1

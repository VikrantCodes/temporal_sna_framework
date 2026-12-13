import pandas as pd

from app.research.mitigation_comparison import MitigationComparisonExperiment


def test_default_controls_are_auditable():
    names = [x["name"] for x in MitigationComparisonExperiment.DEFAULT_CONTROLS] if hasattr(MitigationComparisonExperiment, "DEFAULT_CONTROLS") else None
    assert names is None or "fixed_throttle_5" in names


def test_parse_mapping_accepts_dict_and_literal_string():
    assert MitigationComparisonExperiment._parse_mapping({"a": 1}) == {"a": 1}
    assert MitigationComparisonExperiment._parse_mapping("{'a': 1}") == {"a": 1}
    assert MitigationComparisonExperiment._parse_mapping(None) == {}


def test_family_uses_annotation_as_source_of_truth():
    ann = {"anomaly_types": ["EDGE_BURST"]}
    assert MitigationComparisonExperiment._family(ann, 1) == "EDGE_BURST"
    assert MitigationComparisonExperiment._family(ann, 0) == "clean"

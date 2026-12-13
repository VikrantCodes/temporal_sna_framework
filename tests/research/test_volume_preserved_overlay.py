from __future__ import annotations
from pathlib import Path

import yaml


def test_volume_preserved_overlay_is_a_paired_variant_of_model_expansion():
    root = Path(__file__).resolve().parents[2]
    base = yaml.safe_load((root / "research_model_expansion_overlay.yaml").read_text(encoding="utf-8"))
    paired = yaml.safe_load((root / "research_model_expansion_volume_preserved_overlay.yaml").read_text(encoding="utf-8"))
    base_templates = base["benchmark"]["protocol"]["anomaly_families"]
    paired_templates = paired["benchmark"]["injection_templates"]
    assert paired["run"]["artifact_root"] != base["run"]["artifact_root"]
    assert [x["anomaly_type"] for x in paired_templates] == base_templates
    assert all(x.get("preserve_volume") is True for x in paired_templates)
    assert [x.get("mode") for x in paired_templates] == [None, None, None, "densify", None, "hub"]

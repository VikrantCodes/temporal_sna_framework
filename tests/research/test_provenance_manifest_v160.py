import json
from pathlib import Path

from app.research.provenance_manifest import build_provenance_manifest


def test_provenance_manifest_hashes_inputs_and_configs_without_claiming_validity(tmp_path):
    project = tmp_path / "project"
    (project / "app").mkdir(parents=True)
    (project / "config").mkdir()
    (project / "app" / "sample.py").write_text("VALUE = 1\n")
    external_data = tmp_path / "external_dataset.csv"
    external_data.write_text("event_id,timestamp\ne1,1\n")
    (project / "config" / "research.yaml").write_text("window_minutes: 60\n")
    manifest = build_provenance_manifest(
        project, input_files=[external_data], config_files=["config/research.yaml"],
        seed_roster=[11, 22], declared_splits={"train_end": 10, "test_start": 20},
        declared_command=["python", "research.py", "--seed", "11"],
    )
    assert manifest["schema_version"] == "temporal_sna_research_provenance_v1"
    assert manifest["input_files"][0]["sha256"]
    assert manifest["input_files"][0]["path"] == str(external_data.resolve())
    assert manifest["config_files"][0]["sha256"]
    assert manifest["seed_roster"] == [11, 22]
    assert manifest["scientific_status"] == "PROVENANCE_ONLY_NOT_SCIENTIFIC_VALIDATION"

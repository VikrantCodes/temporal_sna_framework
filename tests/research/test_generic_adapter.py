from pathlib import Path
from app.ingestion.generic_adapter import GenericTabularAdapter


def test_generic_csv_adapter(tmp_path: Path):
    p = tmp_path / "edges.csv"
    p.write_text("source,target,timestamp,type\na,b,1735689600,mention\nb,c,1735690500,reply\n", encoding="utf-8")
    adapter = GenericTabularAdapter({
        "name": "tiny",
        "file_path": str(p),
        "source_column": "source",
        "target_column": "target",
        "timestamp_column": "timestamp",
        "interaction_type_column": "type",
        "timestamp_unit": "s",
    })
    adapter.load()
    assert len(list(adapter.iter_events())) == 2

"""
Adapter factory — the ONLY place that knows about concrete adapters.
"""

from app.ingestion.base_adapter import DatasetAdapter
from app.ingestion.higgs_adapter import HiggsAdapter


ADAPTER_REGISTRY: dict[str, type[DatasetAdapter]] = {
    "higgs": HiggsAdapter,
    # future: "reddit": RedditAdapter,
    # future: "college_msg": CollegeMsgAdapter,
    # future: "csv": GenericCSVAdapter,
}


def get_adapter(name: str, config: dict) -> DatasetAdapter:
    """Instantiate an adapter by name."""
    if name not in ADAPTER_REGISTRY:
        raise ValueError(
            f"Unknown adapter '{name}'. "
            f"Available: {list(ADAPTER_REGISTRY.keys())}"
        )
    return ADAPTER_REGISTRY[name](config)
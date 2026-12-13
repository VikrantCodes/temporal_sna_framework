"""Research model registry and capability-aware construction."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Any


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    factory: Callable[[dict], Any]
    backends: tuple[str, ...] = ("cpu", "cuda", "mps", "xpu")


_REGISTRY: dict[str, ModelSpec] = {}


def register(spec: ModelSpec) -> None:
    _REGISTRY[spec.name] = spec


def _ensure_registry() -> None:
    """Import model families independently so one optional failure cannot hide others."""
    optional_imports = (
        ("app.models.ml.isolation_forest", "app.models.ml.one_class_svm", "app.models.ml.local_outlier_factor", "app.models.ml.change_point_cusum", "app.models.ml.hbos", "app.models.ml.robust_covariance", "app.models.ml.midas_stream"),
        ("app.models.dl.lstm_autoencoder", "app.models.dl.sequence_autoencoders"),
        ("app.models.gnn.temporal_gnn", "app.models.gnn.sparse_attention_temporal", "app.models.gnn.static_graph_autoencoders", "app.models.gnn.tgat_reference", "app.models.gnn.dominant_reference"),
    )
    import importlib
    for group in optional_imports:
        for module_name in group:
            try:
                importlib.import_module(module_name)
            except Exception:
                # Construction reports a clear error if an enabled model needs
                # an unavailable optional dependency. Keep all other models usable.
                continue


def get_model(name: str, config: dict | None = None):
    _ensure_registry()
    if name not in _REGISTRY:
        raise KeyError(f"Unknown research model '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name].factory(config or {})


def list_models() -> list[dict]:
    _ensure_registry()
    return [
        {"name": s.name, "family": s.family, "backends": list(s.backends)}
        for s in sorted(_REGISTRY.values(), key=lambda x: x.name)
    ]


def register_enabled_reference_models(model_configs: dict | None = None) -> list[str]:
    """Register experimental reference models only when named and enabled in config.

    MIDAS uses event-stream input, while TGAT/DOMINANT references use feature
    matrices. They are deliberately opt-in and explicitly marked as references.
    """
    configured = model_configs or {}
    ref_classes = {
        "ml.midas_edge_stream_reference": ("app.models.ml.midas_stream", "MIDASEdgeStreamReference"),
        "gnn.tgat_temporal_reference": ("app.models.gnn.tgat_reference", "TGATTemporalReference"),
        "gnn.dominant_feature_reconstruction_reference": ("app.models.gnn.dominant_reference", "DominantFeatureReconstructionReference"),
    }
    import importlib
    # Explicitly clear stale opt-in entries first. This prevents a previous run in
    # the same Python process from silently changing a later run's model roster.
    for name in ref_classes:
        _REGISTRY.pop(name, None)
    registered = []
    for name, (module_name, class_name) in ref_classes.items():
        cfg = configured.get(name, {}) if isinstance(configured, dict) else {}
        if not isinstance(cfg, dict) or not cfg.get("enabled", False):
            continue
        module = importlib.import_module(module_name)
        factory = getattr(module, class_name)
        family = str(cfg.get("family", "reference"))
        register(ModelSpec(name=name, family=family, factory=factory, backends=("cpu",)))
        registered.append(name)
    return registered

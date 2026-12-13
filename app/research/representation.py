"""Canonical representation builder for all post-baseline research models.

It reuses the existing production components through SNA/features, but does not
run risk/mitigation/LLM or write to the frozen baseline database.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.ingestion import get_adapter
from app.ingestion.generic_adapter import GenericTabularAdapter
from app.preprocessing import EventCleaner, EventNormalizer
from app.streaming import ReplayEngine
from app.graph import DynamicGraphBuilder
from app.sna import SNAEngine
from app.features import TemporalFeatureExtractor

logger = logging.getLogger(__name__)


@dataclass
class RepresentationResult:
    feature_vectors: list[Any]
    snapshots: list[Any]
    sna_features: list[Any]
    dataset_stats: dict[str, Any]
    sna_extended_features: list[dict[str, Any]] = field(default_factory=list)
    stream_metrics: dict[str, Any] = field(default_factory=dict)
    event_stream: list[Any] = field(default_factory=list)


class RepresentationBuilder:
    def __init__(self, config: dict):
        self.config = config
        ds = config["dataset"]
        adapter_name = str(ds["adapter"]).lower()
        if adapter_name in {"csv", "tsv", "jsonl", "parquet", "generic"}:
            self.adapter = GenericTabularAdapter(ds)
        else:
            self.adapter = get_adapter(adapter_name, ds)
        self.cleaner = EventCleaner(config.get("preprocessing", {}).get("cleaner", {}))
        self.normalizer = EventNormalizer(config.get("preprocessing", {}).get("normalizer", {}))
        self.replay = ReplayEngine(config.get("stream", {}))
        self.builder = DynamicGraphBuilder(config.get("graph", {}))
        self.sna = SNAEngine(config.get("sna", {}))
        self.features = TemporalFeatureExtractor(config.get("features", {}))
        self.sna_extended_config = dict(config.get("sna_extended", {}) or {})

    def load_events(self) -> list[Any]:
        self.adapter.load()
        return list(self.adapter.iter_events())

    def run_from_events(self, events, max_windows: int | None = None, dataset_stats: dict[str, Any] | None = None) -> RepresentationResult:
        cleaned = self.cleaner.clean(iter(events))
        normalized = self.normalizer.normalize(cleaned)
        stream_metrics_cfg = dict(self.config.get("streaming_metrics", {}) or {})
        model_cfgs = self.config.get("models", {}) or {}
        capture_events = bool(stream_metrics_cfg.get("capture_events", False)) or any(
            bool(cfg.get("enabled", True)) and str(cfg.get("feature_view", "")).lower() == "event_stream"
            for cfg in model_cfgs.values() if isinstance(cfg, dict)
        )
        stream_observer = None
        replay_input = normalized
        if stream_metrics_cfg.get("enabled", True) or capture_events:
            from app.research.integrated_quality import IncrementalStreamObserver
            stream_observer = IncrementalStreamObserver(capture_events=capture_events)
            replay_input = stream_observer.observe_iter(normalized)
        windows = self.replay.replay(replay_input)
        snapshots = []
        sna_features = []
        feature_vectors = []
        for snap in self.builder.build_from_windows(windows):
            if max_windows is not None and len(feature_vectors) >= max_windows:
                break
            sna = self.sna.compute(snap)
            fv = self.features.extract(sna)
            snapshots.append(snap)
            sna_features.append(sna)
            feature_vectors.append(fv)
            if len(feature_vectors) % 50 == 0:
                logger.info("[Representation] %d windows processed", len(feature_vectors))
        extended_rows: list[dict[str, Any]] = []
        if self.sna_extended_config.get("enabled", False):
            from app.research.sna_extensions import ExtendedSNAExtractor
            extended_rows = ExtendedSNAExtractor(self.sna_extended_config).run(snapshots, sna_features)
        return RepresentationResult(
            feature_vectors=feature_vectors,
            snapshots=snapshots,
            sna_features=sna_features,
            dataset_stats=dataset_stats or {},
            sna_extended_features=extended_rows,
            stream_metrics=stream_observer.summary() if stream_observer is not None else {"status": "disabled"},
            event_stream=list(stream_observer.captured_events) if stream_observer is not None and capture_events else [],
        )

    def run(self, max_windows: int | None = None) -> RepresentationResult:
        self.adapter.load()
        return self.run_from_events(self.adapter.iter_events(), max_windows=max_windows, dataset_stats=self.adapter.stats())
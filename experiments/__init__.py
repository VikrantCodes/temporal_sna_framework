"""Experiment harness subpackage (Module 14)."""

from experiments.baselines import (
    BaseBaseline,
    BaselineResult,
    VolumeBaseline,
    SNABaseline,
    ZScoreBaseline,
    EWMABaseline,
    FusionBaseline,
    build_default_baselines,
)
from experiments.injector import Injector, InjectionRecord, InjectionSpec
from experiments.metrics import compute_detection_metrics, DetectionMetrics

__all__ = [
    "BaseBaseline", "BaselineResult",
    "VolumeBaseline", "SNABaseline",
    "ZScoreBaseline", "EWMABaseline", "FusionBaseline",
    "build_default_baselines",
    "Injector", "InjectionRecord", "InjectionSpec",
    "compute_detection_metrics", "DetectionMetrics",
]
# New research entry point uses deterministic, time-aligned synthetic injection.
from experiments.realistic_injector import RealisticTemporalInjector as Injector

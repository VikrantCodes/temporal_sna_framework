from __future__ import annotations

import numpy as np
import pandas as pd

import app.research.remaining_phases as remaining_module
from app.research.remaining_phases import RemainingResearchPhases


class MemoryArtifacts:
    def __init__(self):
        self.json = {}
        self.frames = {}

    def write_json(self, name, payload, stage=None):
        self.json[(stage, name)] = payload

    def write_dataframe(self, name, frame, stage=None):
        self.frames[(stage, name)] = frame.copy()

    def write_jsonl(self, name, payload, stage=None):
        self.json[(stage, name)] = payload

    def stage_dir(self, name):
        from pathlib import Path
        return Path('/tmp') / name


def test_enabled_phase_exception_is_recorded_without_aborting_later_phases(monkeypatch):
    class BrokenTwin:
        def __init__(self, config):
            pass
        def run(self, *args, **kwargs):
            raise RuntimeError('test twin failure')

    monkeypatch.setattr(remaining_module, 'TemporalTwinSurrogate', BrokenTwin)
    artifacts = MemoryArtifacts()
    phases = RemainingResearchPhases({'ai_twin': {'enabled': True}}, artifacts)
    result = phases.run(
        feature_df=pd.DataFrame({'window_id': [0, 1]}),
        feature_vectors=[], snapshots=[], traditional_events=[], traditional_risks=[],
        labels=None, train_idx=np.array([0]), val_idx=np.array([1]), test_idx=np.array([1]),
        builder=None, anomaly_config={}, mitigation_config={},
    )
    assert result['ai_twin']['status'] == 'failed'
    assert 'test twin failure' in result['ai_twin']['error']
    assert result['agentic']['status'] == 'disabled'
    assert result['collective_controller']['status'] == 'disabled'
    assert ('phases', 'remaining_phases.json') in artifacts.json
    assert ('twin', 'twin_surrogate.json') in artifacts.json


def test_missing_independent_inputs_are_not_reported_as_completed(monkeypatch):
    artifacts = MemoryArtifacts()
    phases = RemainingResearchPhases({
        'risk_learning': {'enabled': True, 'labels_path': None},
        'generalization': {'enabled': True, 'dataset_paths': []},
        'representation_parity': {'enabled': False},
    }, artifacts)
    # Only checks the risk learning path here. Generalization is allowed to
    # return its documented awaiting-independent-data status.
    result = phases.run(
        feature_df=pd.DataFrame({'window_id': [0, 1], 'feature': [0.0, 1.0]}),
        feature_vectors=[], snapshots=[], traditional_events=[], traditional_risks=[],
        labels=None, train_idx=np.array([0]), val_idx=np.array([1]), test_idx=np.array([1]),
        builder=None, anomaly_config={}, mitigation_config={},
    )
    assert result['risk_learning']['status'] == 'pending_data'
    assert result['generalization']['status'] == 'awaiting_independent_dataset_and_labels'

from __future__ import annotations
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.core.schema import CanonicalEvent
from app.research import injected_timeline_simulation as sim


class FakeAdapter:
    def __init__(self, events):
        self.events = events
    def load(self): pass
    def iter_events(self):
        yield from self.events
    def stats(self):
        return {"total": len(self.events), "mode": "test", "skipped": 0}


def _events(n_windows=100, events_per_window=120):
    anchor = datetime(2020, 1, 1, tzinfo=timezone.utc)
    rows=[]
    for w in range(n_windows):
        for i in range(events_per_window):
            nodes=[f"u{k}" for k in range(40)]
            src=nodes[(i*7+w) % len(nodes)]
            tgt=nodes[(i*11+w+1) % len(nodes)]
            if src==tgt: tgt=nodes[(nodes.index(tgt)+1)%len(nodes)]
            rows.append(CanonicalEvent(
                event_id=f"e-{w}-{i}",
                timestamp=anchor+timedelta(minutes=15*w,seconds=(i*17)%899),
                source_node=src,target_node=tgt,
                interaction_type="retweet" if i%3 else "reply",weight=1.0,metadata={"dataset":"fixture"},
            ))
    return rows


def test_prepared_simulation_uses_all_six_families_and_keeps_truth_sidecar_separate(tmp_path, monkeypatch):
    events=_events()
    monkeypatch.setattr(sim, "get_adapter", lambda name, cfg: FakeAdapter(events))
    cfg={
        "dataset":{"name":"fake","adapter":"higgs","file_path":"unused.txt","mode":"full"},
        "stream":{"window_minutes":15,"replay_speed":"fast","start_time":None,"end_time":None},
        "anomaly":{"min_history_windows":12},
        "storage":{"path":"data/db/should-not-be-used.sqlite"},
        "preprocessing":{"cleaner":{"deduplicate":True},"normalizer":{"lowercase_nodes":True}},
    }
    prepared=sim.prepare_injected_simulation(
        cfg, project_root=tmp_path, simulation_id="a"*32, seed=55,
        severity="low", preserve_volume=False, max_events=10000, max_windows=100,
    )
    assert len(prepared.records)==6
    assert {r["anomaly_type"] for r in prepared.records}=={x for x,_ in sim.SIMULATION_FAMILIES}
    assert prepared.config["storage"]["path"].endswith("simulation.sqlite")
    assert (prepared.artifact_dir/"ground_truth_labels.csv").is_file()
    assert (prepared.artifact_dir/"injection_records.json").is_file()
    assert prepared.config.get("benchmark",{}).get("labels_path") is None
    # No injection metadata has been converted into detector labels in config.
    assert "ground_truth_by_window" not in prepared.config
    original_by_time={e.event_id:e for e in events}
    for record in prepared.records:
        inj_id=record["injection_id"]
        generated=[e for e in prepared.events if e.metadata.get("synthetic") and e.metadata.get("injection_id")==inj_id]
        target_start=datetime.fromisoformat(record["start_time"])
        historically_seen={e.source_node for e in events if e.timestamp < target_start}
        historically_seen|={e.target_node for e in events if e.timestamp < target_start}
        assert all(e.source_node in historically_seen and e.target_node in historically_seen for e in generated)
    assert prepared.config["dataset"]["name"].endswith("_injected_simulation")

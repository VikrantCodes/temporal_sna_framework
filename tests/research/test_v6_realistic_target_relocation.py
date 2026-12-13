from __future__ import annotations
from datetime import datetime, timezone
from types import SimpleNamespace
from app.research.benchmark import _relocate_realistic_targets_to_observed_windows


def test_relocation_moves_targets_to_populated_baseline_windows_without_leaving_split():
    base = 1_700_000_000
    width = 3600
    events=[]
    # Populated windows 0..59 except 31 and 46; every event uses known historical nodes.
    for w in range(60):
        if w in {31,46}:
            continue
        t=datetime.fromtimestamp(base + w*width + 30, tz=timezone.utc)
        events.append(SimpleNamespace(timestamp=t, event_id=f'e{w}', source_node='a', target_node='b'))
    cfg={'stream':{'window_minutes':60},'anomaly':{'min_history_windows':5}}
    builder=SimpleNamespace(config=cfg)
    rows=[
      {'partition':'validation','anomaly_type':'STAR_PATTERN','seed':11,'target_window':31,'duration_windows':1,'effective_duration_windows':1},
      {'partition':'validation','anomaly_type':'BRIDGE_NODE','seed':12,'target_window':34,'duration_windows':1,'effective_duration_windows':1},
      {'partition':'test','anomaly_type':'CASCADE_SHAPE','seed':21,'target_window':46,'duration_windows':1,'effective_duration_windows':1},
      {'partition':'test','anomaly_type':'SOCKPUPPET_CLUSTER','seed':22,'target_window':49,'duration_windows':1,'effective_duration_windows':1},
    ]
    plan={'n_windows':60,'guard_windows':1,'min_injection_separation_windows_by_partition':{'validation':2,'test':2},'partition_bounds':{'train':{'start':0,'end':29},'validation':{'start':30,'end':44},'test':{'start':45,'end':59}},'all_injections':[dict(r) for r in rows],'validation':[dict(r) for r in rows if r['partition']=='validation'],'test':[dict(r) for r in rows if r['partition']=='test']}
    got=_relocate_realistic_targets_to_observed_windows(events,builder,plan)
    audit=got['realistic_target_placement_audit']
    assert audit['status']=='complete' and audit['total_targets_moved']>=1
    for row in got['all_injections']:
        t=row['target_window']; assert sum(1 for e in events if int((e.timestamp.timestamp()-base)//width)==t)>0
        part=got['partition_bounds'][row['partition']] if 'partition_bounds' in got else {'start': {'validation':30,'test':45}[row['partition']], 'end': {'validation':44,'test':59}[row['partition']]}
        assert part['start'] <= t <= part['end']

def test_relocation_rejects_no_populated_candidate_span():
    base=1_700_000_000; width=3600
    events=[SimpleNamespace(timestamp=datetime.fromtimestamp(base+30,tz=timezone.utc),event_id='a',source_node='x',target_node='y')]
    builder=SimpleNamespace(config={'stream':{'window_minutes':60},'anomaly':{'min_history_windows':0}})
    row={'partition':'validation','anomaly_type':'TEMPORAL_DRIFT','seed':1,'target_window':2,'duration_windows':1,'effective_duration_windows':4}
    plan={'n_windows':10,'guard_windows':0,'min_injection_separation_windows_by_partition':{'validation':4},'partition_bounds':{'validation':{'start':0,'end':9},'test':{'start':0,'end':9}},'all_injections':[row],'validation':[row],'test':[]}
    import pytest
    with pytest.raises(ValueError, match='no populated baseline window-span candidates'):
        _relocate_realistic_targets_to_observed_windows(events,builder,plan)

from __future__ import annotations
import importlib.util
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'run_v6_remaining_workflow.py'
spec = importlib.util.spec_from_file_location('v6wf_seed_test', SCRIPT)
workflow = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(workflow)


def _base_config(tmp_path):
    families = ['NODE_ACTIVITY_BURST', 'EDGE_BURST', 'COORDINATED_GROUP',
                'COMMUNITY_PERTURBATION', 'TEMPORAL_DRIFT', 'NETWORK_STRUCTURAL_CHANGE']
    path = tmp_path / 'research.yaml'
    path.write_text(yaml.safe_dump({'benchmark': {'protocol': {
        'anomaly_families': families,
        'validation_seeds': [101, 201, 301, 401, 501, 601],
        'test_seeds': [1001, 1101, 1201, 1301, 1401, 1501],
    }}}), encoding='utf-8')
    return path


def _families():
    return sorted(['NODE_ACTIVITY_BURST','EDGE_BURST','COORDINATED_GROUP','TEMPORAL_DRIFT','STAR_PATTERN',
                   'BRIDGE_NODE','CASCADE_SHAPE','SOCKPUPPET_CLUSTER','COMMUNITY_PERTURBATION','NETWORK_STRUCTURAL_CHANGE'])


def test_legacy_six_family_seed_arrays_expand_by_family_identity(tmp_path):
    path = _base_config(tmp_path)
    protocol = {'families_per_partition': 3, 'validation_seeds': [101,201,301,401,501,601],
                'test_seeds': [1001,1101,1201,1301,1401,1501]}
    audit = workflow._normalize_family_seed_lists(protocol, path, _families())
    assert len(protocol['validation_seeds']) == len(protocol['test_seeds']) == 10
    val = dict(zip(_families(), protocol['validation_seeds']))
    assert val['NODE_ACTIVITY_BURST'] == 101
    assert val['EDGE_BURST'] == 201
    assert val['COORDINATED_GROUP'] == 301
    assert val['COMMUNITY_PERTURBATION'] == 401
    assert val['TEMPORAL_DRIFT'] == 501
    assert val['NETWORK_STRUCTURAL_CHANGE'] == 601
    assert len(set(protocol['validation_seeds'])) == 10
    assert len(set(protocol['test_seeds'])) == 10
    assert set(protocol['validation_seeds']).isdisjoint(protocol['test_seeds'])
    assert audit['partitions']['validation']['mode'] == 'expanded_legacy_family_seed_list'
    assert audit['partitions']['test']['mode'] == 'expanded_legacy_family_seed_list'


def test_three_selected_seed_values_are_preserved(tmp_path):
    path = _base_config(tmp_path)
    protocol = {'families_per_partition': 3, 'validation_seeds': [7,8,9], 'test_seeds': [17,18,19]}
    workflow._normalize_family_seed_lists(protocol, path, _families())
    assert protocol['validation_seeds'] == [7,8,9]
    assert protocol['test_seeds'] == [17,18,19]


def test_rotation_schedule_covers_all_families_for_seeds_spaced_by_100():
    from app.research.benchmark_plan import build_benchmark_plan
    family_list = _families()
    templates = [{'anomaly_type': fam, 'severity':'medium', 'duration_windows':1,
                  **({'ramp_windows':5,'persist_windows':2} if fam == 'TEMPORAL_DRIFT' else {})}
                 for fam in family_list]
    val_seeds = list(range(101,1101,100))
    test_seeds = list(range(2001,2902,100))
    val_seen, test_seen = set(), set()
    for idx, seed in enumerate([1701,1801,1901,2001,2101,2201,2301,2401,2501,2601]):
        cfg = {'benchmark': {'train_fraction':0.6,'validation_fraction':0.2,'tolerance':2,'seed':42,
            'injection_templates':templates, '_seed_override':seed,
            'protocol': {'name':'balanced_recovery_isolated_family_v3','families_per_partition':3,
                'randomize_target_windows':True,'guard_windows':5,'anomaly_families':family_list,
                'validation_seeds':val_seeds,'test_seeds':test_seeds,'_family_rotation_offset':idx}}}
        plan = build_benchmark_plan(cfg, n_windows=672)
        val_seen.update(x['anomaly_type'] for x in plan['validation'])
        test_seen.update(x['anomaly_type'] for x in plan['test'])
    assert val_seen == set(family_list)
    assert test_seen == set(family_list)


def test_rotation_map_covers_all_ten_offsets_without_mutating_seeds(tmp_path):
    path = _base_config(tmp_path)
    protocol = {}
    seeds = [1701,1801,1901,2001,2101,2201,2301,2401,2501,2601]
    mapping = workflow._install_family_rotation_map(protocol, seeds, 10)
    assert [mapping[str(x)] for x in seeds] == list(range(10))
    assert seeds == [1701,1801,1901,2001,2101,2201,2301,2401,2501,2601]


def test_unmappable_legacy_seed_list_fails_closed(tmp_path):
    path = tmp_path / 'research.yaml'
    path.write_text(yaml.safe_dump({'benchmark': {'protocol': {'anomaly_families':['K','L','M','N','O','P']}}}), encoding='utf-8')
    protocol = {'families_per_partition':3,'validation_seeds':[1,2,3,4,5,6]}
    try:
        workflow._normalize_family_seed_lists(protocol, path, list('ABCDEFGHIJ'))
    except ValueError as exc:
        assert 'refusing to guess' in str(exc)
    else:
        raise AssertionError('must reject seed mappings with unmatched legacy family names')

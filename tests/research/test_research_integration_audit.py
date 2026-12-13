from __future__ import annotations

import json
from pathlib import Path

from audit_research_integration import audit_run


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def test_audit_detects_phase_state_desynchronization_and_remote_endpoint(tmp_path):
    run = tmp_path
    _write(run / 'execution_contract.json', {
        'frozen_baseline': {'status': 'passed', 'verified_hashes': 61, 'expected_hashes': 61},
        'phases': {'ai_twin': {'enabled': True, 'status': 'complete', 'reported_status': 'complete'}},
        'models': {},
    })
    _write(run / 'summary.json', {'remaining_phases': {'ai_twin': {'enabled': True, 'status': 'complete'}}})
    _write(run / 'phases' / 'remaining_phases.json', {'ai_twin': {'enabled': True, 'status': 'failed', 'error': 'mock'}})
    _write(run / 'manifest.json', {'config': {'ai_twin': {'enabled': True}, 'agentic': {
        'enabled': True, 'local_only': True,
        'lm_studio': {'base_url': 'https://example.invalid/v1', 'model': 'test-model'},
    }}})

    report = audit_run(run)
    assert report['status'] == 'failed_integration_checks'
    assert any('phase_status_mismatch' in item for item in report['failures'])
    assert 'agentic:local_only_endpoint_contract_failed' in report['failures']


def test_audit_does_not_treat_pending_independent_data_as_success_or_code_failure(tmp_path):
    run = tmp_path
    _write(run / 'execution_contract.json', {
        'frozen_baseline': {'status': 'passed', 'verified_hashes': 61, 'expected_hashes': 61},
        'phases': {'risk_learning': {'enabled': True, 'status': 'pending_data', 'reported_status': 'pending_data'}},
        'models': {},
    })
    pending = {'enabled': True, 'status': 'pending_data', 'reason': 'risk labels required'}
    _write(run / 'summary.json', {'remaining_phases': {'risk_learning': pending}})
    _write(run / 'phases' / 'remaining_phases.json', {'risk_learning': pending})
    _write(run / 'manifest.json', {'config': {'risk_learning': {'enabled': True}, 'agentic': {'enabled': False}}})
    report = audit_run(run)
    assert report['status'] == 'integration_checks_passed_with_pending_work'
    assert report['failures'] == []
    assert any('risk_learning:enabled_but_not_complete' in warning for warning in report['warnings'])

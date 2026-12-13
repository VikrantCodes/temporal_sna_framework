from __future__ import annotations

from app.models.gnn.sparse_attention_temporal import deterministic_device_choice


def test_deterministic_mps_run_falls_back_to_cpu():
    assert deterministic_device_choice("mps", True, "cpu") == ("cpu", True)


def test_nondeterministic_policy_does_not_force_cpu():
    assert deterministic_device_choice("mps", False, "cpu") == ("mps", False)


def test_cpu_and_cuda_resolutions_are_unchanged():
    assert deterministic_device_choice("cpu", True, "cpu") == ("cpu", False)
    assert deterministic_device_choice("cuda", True, "cpu") == ("cuda", False)


def test_explicit_allow_mps_override_is_respected():
    assert deterministic_device_choice("mps", True, "allow") == ("mps", False)

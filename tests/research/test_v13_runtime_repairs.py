from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import json

from app.agent.lm_studio_runtime_patch import choose_model, _assistant_content
from app.research.topology_twin_runtime_bridge import classify_skill_gate, wrap_run_topology_digital_twin


def test_choose_model_never_selects_embedding_and_prefers_qwen35():
    models = ["text-embedding-nomic-embed-text-v1.5", "lfm2.5-8b-a1b", "qwen3.5-2b"]
    assert choose_model(models) == "qwen3.5-2b"
    assert choose_model(["text-embedding-nomic-embed-text-v1.5"]) is None
    assert choose_model(models, configured="lfm2.5-8b-a1b") == "lfm2.5-8b-a1b"
    assert choose_model(models, configured="missing-model") is None


def test_assistant_content_empty_and_multimodal_text():
    assert _assistant_content({"content": "  "}) == ""
    assert _assistant_content({"content": [{"type": "text", "text": "ok"}]}) == "ok"


def test_twin_skill_gate_pass_fail_and_inconclusive():
    assert classify_skill_gate({"ci_low": 0.01, "ci_high": 0.25, "skill": 0.12, "n_windows": 20})["status"] == "PASS_HELDOUT_SKILL_WITH_CI"
    assert classify_skill_gate({"ci_low": -0.3, "ci_high": -0.01, "skill": -0.1, "n_windows": 20})["status"] == "FAIL_HELDOUT_SKILL_WITH_CI"
    assert classify_skill_gate({"ci_low": -0.1, "ci_high": 0.1, "skill": 0.0, "n_windows": 20})["status"] == "INCONCLUSIVE_HELDOUT_SKILL"
    assert classify_skill_gate({"ci_low": 0.2, "ci_high": 0.3, "skill": 0.24, "n_windows": 2})["status"] == "INCONCLUSIVE_HELDOUT_SKILL"


def test_twin_wrapper_persists_gate_artifact(tmp_path):
    def fake_run(events, output_dir, **kwargs):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        return {"status": "COMPLETE_REVIEW_REQUIRED", "forecast_selection": {"moving_block_bootstrap_skill_ci": {"ci_low": 0.02, "ci_high": 0.12, "skill": 0.07, "n_windows": 20, "confirmatory_unseen_holdout_attested": False}}}
    wrapped = wrap_run_topology_digital_twin(fake_run)
    result = wrapped([], tmp_path)
    assert result["skill_gate_status"] == "PASS_HELDOUT_SKILL_WITH_CI"
    assert result["confirmatory_gate_pass"] is False
    saved = json.loads((tmp_path / "topology_twin_gate.json").read_text())
    assert saved["status"] == "PASS_HELDOUT_SKILL_WITH_CI"


def test_agentic_role_bridge_wraps_divergent_evaluator(tmp_path):
    from app.research.agentic_role_bridge import install_agentic_role_bridge
    class Artifact:
        def __init__(self): self.run_dir = tmp_path; self.written = {}
        def write_json(self, n, p, s): self.written[(s, n)] = p
        def write_dataframe(self, n, frame, s):
            (tmp_path / s).mkdir(parents=True, exist_ok=True)
            frame.to_csv(tmp_path / s / n, index=False)
    class FakeEvaluator:
        def __init__(self): self.config = {"sample_size": 2}; self.artifacts = Artifact()
        @staticmethod
        def _choose_indices(events, labels, test_idx, sample_size, annotations=None): return [0, 1], {0: "clean", 1: "positive"}
        @staticmethod
        def _load_benchmark_annotations(artifacts): return {}
        def run(self, feature_vectors, snapshots, events, risks, labels, test_idx):
            return {"enabled": True, "agent_stats": {"llm_calls": 2, "llm_success": 1, "fallback": 1}}
    install_agentic_role_bridge(FakeEvaluator)
    evaluator = FakeEvaluator()
    features = [SimpleNamespace(window_id=i, scalars={"delta": float(i)}, node_deltas={"nodes": [{"node": f"n{i}", "delta": 1}]}) for i in range(2)]
    events = [SimpleNamespace(window_id=i, score=.5) for i in range(2)]
    risks = [SimpleNamespace(risk_level="medium", risk_score=.5) for _ in range(2)]
    result = evaluator.run(features, [None, None], events, risks, [0, 1], [0, 1])
    assert result["agent_roles"]["enabled"] is True
    assert result["agent_roles"]["sampled_role_decisions"] == 2
    assert result["agent_roles"]["external_actions_executed"] == 0
    assert (tmp_path / "agentic" / "agent_role_trace.csv").is_file()


def test_lm_client_patch_retries_empty_truncated_response(monkeypatch):
    from app.agent import lm_studio_runtime_patch as patch
    class FakeClient:
        def __init__(self):
            self.enabled = True; self.model = ""; self.base_url = "http://127.0.0.1:1234"
            self.timeout = 1; self.temperature = 0.0; self.max_tokens = 64
            self._cached_model = None; self._last_error = ""
        def list_models(self): return ["text-embedding-nomic-embed-text-v1.5", "qwen3.5-2b"]
        def _resolve_model(self): return None
        def health(self): return {"enabled": self.enabled}
    responses = [
        (200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}),
        (200, {"choices": [{"message": {"content": "TEMPORAL_SNA_LMSTUDIO_OK"}, "finish_reason": "stop"}]}),
    ]
    monkeypatch.setattr(patch, "_post_json", lambda *a, **k: responses.pop(0))
    patch.patch_lm_studio_client(FakeClient)
    client = FakeClient()
    answer = client.chat("system", "user")
    assert answer == "TEMPORAL_SNA_LMSTUDIO_OK"
    assert client._v13_last_trace["success"] is True
    assert len(client._v13_last_trace["attempts"]) == 2
    assert client._cached_model == "qwen3.5-2b"


def test_lm_client_patch_rejects_empty_content_after_retry(monkeypatch):
    from app.agent import lm_studio_runtime_patch as patch
    class FakeClient:
        def __init__(self):
            self.enabled = True; self.model = "qwen3.5-2b"; self.base_url = "http://127.0.0.1:1234"
            self.timeout = 1; self.temperature = 0.0; self.max_tokens = 64
            self._cached_model = None; self._last_error = ""
        def list_models(self): return ["qwen3.5-2b"]
        def _resolve_model(self): return None
        def health(self): return {"enabled": self.enabled}
    monkeypatch.setattr(patch, "_post_json", lambda *a, **k: (200, {"choices": [{"message": {"content": "", "reasoning_content": "thinking only"}, "finish_reason": "length"}]}))
    patch.patch_lm_studio_client(FakeClient)
    client = FakeClient()
    assert client.chat("system", "user") is None
    assert client._v13_last_trace["success"] is False
    assert "empty_assistant_content" in client._last_error

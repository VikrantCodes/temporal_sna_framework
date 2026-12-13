from app.execution.environment import ExecutionEnvironment


def test_environment_has_cpu():
    env = ExecutionEnvironment()
    assert env.available("cpu")
    assert env.preferred_torch_device() in {"cpu", "cuda", "mps", "xpu"}

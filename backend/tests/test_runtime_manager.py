import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.runtime import LocalRuntime


class FakeProcess:
    def __init__(self):
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


def test_environment_binds_services_to_loopback(tmp_path):
    manager = LocalRuntime(tmp_path)
    env = manager._environment({"MCP_PORT": "8001"})
    assert env["MCP_HOST"] == "127.0.0.1"
    assert env["MCP_PORT"] == "8001"
    assert env["MCP_URL"] == "http://127.0.0.1:8001/mcp"


def test_runtime_uses_configured_local_ports_and_rejects_invalid_ports(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_PORT", "8123")
    monkeypatch.setenv("API_PORT", "8124")
    manager = LocalRuntime(tmp_path)
    assert manager._environment()["MCP_URL"] == "http://127.0.0.1:8123/mcp"
    assert manager._environment()["MCP_HOST"] == "127.0.0.1"
    monkeypatch.setenv("MCP_PORT", "70000")
    import pytest
    with pytest.raises(ValueError, match="MCP_PORT"):
        manager.start_mcp()


def test_start_is_idempotent_when_health_check_passes(tmp_path):
    created = []

    def popen(*args, **kwargs):
        created.append(args)
        return FakeProcess()

    manager = LocalRuntime(tmp_path, popen=popen)
    assert manager._start("test", ["unused"], lambda: True, 1, {}) is None
    assert created == []


def test_http_readiness_requires_ready_payload(tmp_path, monkeypatch):
    class Response:
        status = 200
        def __init__(self, payload): self.payload = payload
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return self.payload

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response(b'{"status":"ready"}'))
    assert LocalRuntime._http_ready("http://127.0.0.1/health/ready")
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response(b'{"status":"ok"}'))
    assert not LocalRuntime._http_ready("http://127.0.0.1/health/ready")


def test_api_readiness_requires_local_generation_contract(tmp_path, monkeypatch):
    class Response:
        status = 200
        def __init__(self, payload): self.payload = payload
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self):
            import json
            return json.dumps(self.payload).encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response({"status": "ready", "answer_generation": "remote"}))
    assert not LocalRuntime._api_ready("http://127.0.0.1/health/ready")
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response({"status": "ready", "answer_generation": "local", "remote_inference": False, "generation_diagnostics": True, "answer_prompt_version": "grounded-local-v3"}))
    assert LocalRuntime._api_ready("http://127.0.0.1/health/ready")
    # A missing or legacy payload must never satisfy readiness.
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response({"status": "ready", "cohere_configured": True}))
    assert not LocalRuntime._api_ready("http://127.0.0.1/health/ready")


def test_start_api_requires_no_generation_credential(tmp_path, monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    manager = LocalRuntime(tmp_path)
    captured = {}
    monkeypatch.setattr(
        manager, "_start",
        lambda name, command, ready, timeout, env: captured.update(name=name, command=command, env=env) or None,
    )
    assert manager.start_api() is None
    assert captured["name"] == "api"
    assert "COHERE_API_KEY" not in captured["env"]
    assert captured["env"]["MCP_HOST"] == "127.0.0.1"


def test_start_reports_unhealthy_port_conflict_without_terminating_owner(tmp_path, monkeypatch):
    manager = LocalRuntime(tmp_path, popen=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not spawn")))
    monkeypatch.setattr(manager, "_port_open", lambda port: True)
    with pytest.raises(RuntimeError, match="Port conflict.*no process was terminated"):
        manager._start("api", ["unused"], lambda: False, 1, {"API_PORT": "8456"})


def test_rerun_does_not_spawn_duplicate_for_unhealthy_owned_process(tmp_path, monkeypatch):
    child = FakeProcess()
    child.returncode = None
    manager = LocalRuntime(tmp_path, popen=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not spawn")))
    manager.processes["api"] = child
    monkeypatch.setattr("notebooks.runtime.time.sleep", lambda _seconds: None)
    with pytest.raises(TimeoutError, match="refusing to start a duplicate"):
        manager._start("api", ["unused"], lambda: False, 0, {"API_PORT": "8456"})
    assert child.poll() is None


def test_close_stops_only_owned_child_processes(tmp_path):
    child = FakeProcess()
    manager = LocalRuntime(tmp_path, popen=lambda *a, **k: child)
    manager.processes["owned"] = child
    manager.close()
    assert child.terminated
    assert manager.processes == {}

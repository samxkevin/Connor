import sys
from pathlib import Path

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


def test_start_is_idempotent_when_health_check_passes(tmp_path):
    created = []

    def popen(*args, **kwargs):
        created.append(args)
        return FakeProcess()

    manager = LocalRuntime(tmp_path, popen=popen)
    assert manager._start("test", ["unused"], lambda: True, 1, {}) is None
    assert created == []


def test_close_stops_only_owned_child_processes(tmp_path):
    child = FakeProcess()
    manager = LocalRuntime(tmp_path, popen=lambda *a, **k: child)
    manager.processes["owned"] = child
    manager.close()
    assert child.terminated
    assert manager.processes == {}

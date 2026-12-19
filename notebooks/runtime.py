"""Idempotent process manager for local MCP and FastAPI services."""
from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import time


class LocalRuntime:
    def __init__(self, repo_root: str | Path, popen=None):
        self.root = Path(repo_root).resolve()
        self.backend = self.root / "backend"
        self.logs = self.root / ".local-runtime" / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self._popen = popen or subprocess.Popen
        self.processes: dict[str, subprocess.Popen] = {}
        self._log_handles = []

    def _environment(self, overrides: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        extra_paths = [str(self.root), str(self.backend)]
        if env.get("PYTHONPATH"):
            extra_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(extra_paths)
        env.setdefault("MCP_URL", "http://127.0.0.1:8001/mcp")
        env.setdefault("MCP_HOST", "127.0.0.1")
        env.setdefault("MCP_PORT", "8001")
        if overrides:
            env.update({key: str(value) for key, value in overrides.items()})
        return env

    @staticmethod
    def _port_open(port: int, timeout: float = 0.5) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=timeout):
                return True
        except OSError:
            return False

    @staticmethod
    def _http_ready(url: str, timeout: float = 2.0) -> bool:
        try:
            from urllib.request import urlopen
            with urlopen(url, timeout=timeout) as response:
                return 200 <= response.status < 300
        except Exception:
            return False

    def _start(self, name: str, command: list[str], ready, timeout: float, env: dict[str, str]):
        current = self.processes.get(name)
        if current is not None and current.poll() is None and ready():
            return current
        if ready():
            return None

        log_path = self.logs / f"{name}.log"
        log_file = log_path.open("ab", buffering=0)
        self._log_handles.append(log_file)
        process = self._popen(
            command,
            cwd=str(self.backend),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.processes[name] = process
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                tail = log_path.read_text("utf-8", errors="replace")[-5000:]
                raise RuntimeError(f"{name} exited with code {process.returncode}. Recent log:\n{tail}")
            if ready():
                return process
            time.sleep(1)

        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)
        tail = log_path.read_text("utf-8", errors="replace")[-5000:]
        raise TimeoutError(f"{name} did not become ready within {timeout:.0f}s. Recent log:\n{tail}")

    def start_mcp(self, timeout: float = 90):
        """Start a separate MCP process; readiness checks actual protocol tool discovery."""
        env = self._environment({"MCP_HOST": "127.0.0.1", "MCP_PORT": "8001"})
        check = [
            sys.executable,
            "-c",
            "from app.mcp.client import check_ready; import sys; sys.exit(0 if check_ready() else 2)",
        ]

        def ready():
            if not self._port_open(8001):
                return False
            try:
                return subprocess.run(
                    check,
                    cwd=str(self.backend),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=12,
                ).returncode == 0
            except Exception:
                return False

        return self._start(
            "mcp",
            [sys.executable, "-m", "app.mcp.server"],
            ready,
            timeout,
            env,
        )

    def start_api(self, timeout: float = 120):
        """Start FastAPI after MCP; readiness checks PostgreSQL and MCP."""
        env = self._environment({
            "MCP_URL": "http://127.0.0.1:8001/mcp",
            "MCP_HOST": "127.0.0.1",
            "MCP_PORT": "8001",
            "DEMO_EMPLOYEE_ID": "E102",
            "MCP_DEMO_EMPLOYEE_ID": "E102",
            "DATABASE_URL": os.getenv(
                "DATABASE_URL", "postgresql://connor:connor_dev@127.0.0.1:5432/connor"
            ),
        })
        return self._start(
            "api",
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
            lambda: self._http_ready("http://127.0.0.1:8000/health/ready"),
            timeout,
            env,
        )

    def start_all(self):
        self.start_mcp()
        self.start_api()
        return {
            "mcp": "ready: Streamable HTTP protocol and tool discovery passed",
            "api": "ready: PostgreSQL schema and MCP checks passed",
        }

    def close(self):
        """Stop only child processes owned by this manager."""
        for _name, process in reversed(list(self.processes.items())):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
        self.processes.clear()
        for handle in self._log_handles:
            try:
                handle.close()
            except OSError:
                pass
        self._log_handles.clear()

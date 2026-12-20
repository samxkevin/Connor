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
        mcp_port = env.get("MCP_PORT", "8001")
        # Notebook-managed services are always loopback-only, even if the parent
        # environment contains a non-local MCP endpoint.
        env["MCP_HOST"] = "127.0.0.1"
        env["MCP_PORT"] = mcp_port
        env["MCP_URL"] = f"http://127.0.0.1:{mcp_port}/mcp"
        if overrides:
            env.update({key: str(value) for key, value in overrides.items()})
        # Enforce loopback even when callers or inherited environment provide a
        # remote host/URL; only the port is configurable for local sessions.
        env["MCP_HOST"] = "127.0.0.1"
        env["MCP_URL"] = f"http://127.0.0.1:{env.get('MCP_PORT', '8001')}/mcp"
        return env

    @staticmethod
    def _port_open(port: int, timeout: float = 0.5) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=timeout):
                return True
        except OSError:
            return False

    @staticmethod
    def _http_payload(url: str, timeout: float = 2.0) -> dict | None:
        try:
            from urllib.request import urlopen
            import json
            with urlopen(url, timeout=timeout) as response:
                if not 200 <= response.status < 300:
                    return None
                payload = json.loads(response.read().decode("utf-8"))
                return payload if isinstance(payload, dict) else None
        except Exception:
            return None

    @classmethod
    def _http_ready(cls, url: str, timeout: float = 2.0) -> bool:
        payload = cls._http_payload(url, timeout)
        return bool(payload and payload.get("status") == "ready")

    @classmethod
    def _api_ready(cls, url: str, timeout: float = 2.0) -> bool:
        payload = cls._http_payload(url, timeout)
        return bool(payload and payload.get("status") == "ready" and payload.get("cohere_configured") is True and payload.get("generation_diagnostics") is True and payload.get("cohere_protocol") == "v2-system-message" and payload.get("answer_prompt_version") == "grounded-verbatim-v1")

    def _start(self, name: str, command: list[str], ready, timeout: float, env: dict[str, str]):
        current = self.processes.get(name)
        if current is not None and current.poll() is None:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if current.poll() is not None:
                    break
                if ready():
                    return current
                time.sleep(1)
            if current.poll() is None:
                raise TimeoutError(f"Owned {name} process is still alive but not healthy; refusing to start a duplicate. Check {self.logs / (name + '.log')} and resolve the service failure before retrying.")
        if ready():
            return None

        log_path = self.logs / f"{name}.log"
        if self._port_open(int(env.get("MCP_PORT" if name == "mcp" else "API_PORT", "8001" if name == "mcp" else "8000"))):
            if name == "api":
                payload = self._http_payload(f"http://127.0.0.1:{env.get('API_PORT', '8000')}/health/ready")
                if payload and payload.get("status") == "ready" and (payload.get("cohere_configured") is not True or (payload.get("generation_diagnostics") is not True or payload.get("cohere_protocol") != "v2-system-message" or payload.get("answer_prompt_version") != "grounded-verbatim-v1")):
                    raise RuntimeError("A pre-existing FastAPI process is ready but has no Cohere credential. This runtime does not own it, so it was left untouched. Restart the notebook runtime, then execute the Cohere credential cell before FastAPI startup.")
            raise RuntimeError(f"Port conflict: {name} port is open but its expected readiness check failed. Stop the conflicting local service or choose a different {'MCP_PORT' if name == 'mcp' else 'API_PORT'}; no process was terminated.")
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
        port = int(os.getenv("MCP_PORT", "8001"))
        if not 1 <= port <= 65535:
            raise ValueError("MCP_PORT must be between 1 and 65535")
        env = self._environment({"MCP_HOST": "127.0.0.1", "MCP_PORT": str(port)})
        check = [
            sys.executable,
            "-c",
            "from app.mcp.client import check_ready; import sys; sys.exit(0 if check_ready() else 2)",
        ]

        def ready():
            if not self._port_open(port):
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
        """Start FastAPI after MCP with the required Cohere credential inherited."""
        if not os.environ.get("COHERE_API_KEY", "").strip():
            raise RuntimeError("Cohere is required. Configure COHERE_API_KEY in the kernel before starting FastAPI.")
        mcp_port = int(os.getenv("MCP_PORT", "8001"))
        api_port = int(os.getenv("API_PORT", "8000"))
        if not 1 <= api_port <= 65535:
            raise ValueError("API_PORT must be between 1 and 65535")
        ready_url = f"http://127.0.0.1:{api_port}/health/ready"
        owned = self.processes.get("api")
        if owned is not None and owned.poll() is None:
            payload = self._http_payload(ready_url)
            if payload and payload.get("status") == "ready" and (payload.get("cohere_configured") is not True or (payload.get("generation_diagnostics") is not True or payload.get("cohere_protocol") != "v2-system-message" or payload.get("answer_prompt_version") != "grounded-verbatim-v1")):
                # This child predates credential setup. It is safe to restart
                # only because this runtime explicitly owns the process.
                owned.terminate()
                try:
                    owned.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    owned.kill()
                    owned.wait(timeout=3)
        env = self._environment({
            "MCP_URL": f"http://127.0.0.1:{mcp_port}/mcp",
            "MCP_HOST": "127.0.0.1",
            "MCP_PORT": str(mcp_port),
            "DEMO_EMPLOYEE_ID": "E102",
            "MCP_DEMO_EMPLOYEE_ID": "E102",
            "DATABASE_URL": os.getenv(
                "DATABASE_URL", "postgresql://connor:connor_dev@127.0.0.1:5432/connor"
            ),
        })
        return self._start(
            "api",
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(api_port)],
            lambda: self._api_ready(ready_url),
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

"""Fast HTTP front door for the Render free-tier cold-start path.

The gateway binds immediately. Heavy database, policy-index and MCP startup runs
in a background thread; visitors receive a small waiting page until the full
Gradio/FastAPI application is ready. Render probes /health/ready, which checks
that this front door can serve requests, not that every downstream dependency
has already finished booting.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from typing import Any


BOOT_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#101412"><title>CONNOR is starting</title>
<style>
:root{color-scheme:dark;font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#080b09;color:#edf3ee}
*{box-sizing:border-box}body{min-height:100vh;margin:0;display:grid;place-items:center;padding:24px;background:radial-gradient(ellipse at 50% 30%,#1d3b31 0,transparent 55%),#080b09}
main{width:min(100%,520px);padding:34px;border:1px solid #34483d;border-radius:18px;background:#101713eF;box-shadow:0 24px 80px #0008}
.mark{width:42px;height:42px;display:grid;place-items:center;border:1px solid #81a78c;border-radius:10px;color:#b8d78b;font-weight:800;font-size:21px}
.eyebrow{margin:22px 0 8px;color:#9bbba2;font-size:11px;font-weight:700;letter-spacing:.18em;text-transform:uppercase}
h1{margin:0;font-size:clamp(28px,6vw,38px);letter-spacing:-.04em}p{color:#b4c0b8;line-height:1.65}
.track{height:4px;margin:24px 0 14px;overflow:hidden;border-radius:9px;background:#29362e}.track span{display:block;width:35%;height:100%;border-radius:9px;background:#b8d78b;animation:move 1.7s ease-in-out infinite alternate}
small{color:#84968b}@keyframes move{to{transform:translateX(190%)}}
</style></head>
<body><main><div class="mark">C</div><div class="eyebrow">Workplace helpdesk</div>
<h1>CONNOR is waking up</h1><p>The demo is starting after a period of inactivity. This page will open automatically as soon as the helpdesk is ready. You do not need to refresh it.</p>
<div class="track"><span></span></div><small id="state">Starting the helpdesk services…</small></main>
<script>
(async function poll(){
  try{
    const response=await fetch('/health/agent-ready',{cache:'no-store'});
    if(response.ok){location.replace('/');return;}
    if(response.status>=500){document.getElementById('state').textContent='Connecting to the helpdesk services…';}
  }catch(_){document.getElementById('state').textContent='Reconnecting…';}
  window.setTimeout(poll,2500);
})();
</script></body></html>"""


class StartupGateway:
    """ASGI front door that can answer HTTP before the application is booted."""

    def __init__(self, bootstrap: Callable[[asyncio.AbstractEventLoop], Any] | None = None):
        self._bootstrap = bootstrap
        self._target: Any | None = None
        self._failure: str | None = None
        self._lock = threading.Lock()
        self._bootstrap_thread: threading.Thread | None = None

    @property
    def agent_ready(self) -> bool:
        with self._lock:
            return self._target is not None

    def set_target(self, app: Any) -> None:
        with self._lock:
            self._target = app
            self._failure = None

    def set_failure(self, message: str) -> None:
        with self._lock:
            self._failure = message

    def _target_snapshot(self) -> Any | None:
        with self._lock:
            return self._target

    @staticmethod
    async def _respond(send, status: int, body: bytes, content_type: str = "application/json", headers=None):
        response_headers = [
            (b"content-type", content_type.encode("latin-1")),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"cache-control", b"no-store, max-age=0"),
        ]
        if headers:
            response_headers.extend(headers)
        await send({"type": "http.response.start", "status": status, "headers": response_headers})
        await send({"type": "http.response.body", "body": body})

    async def _lifespan(self, receive, send):
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                loop = asyncio.get_running_loop()
                if self._bootstrap is not None:
                    self._bootstrap_thread = threading.Thread(
                        target=self._run_bootstrap, args=(loop,), name="connor-bootstrap", daemon=True
                    )
                    self._bootstrap_thread.start()
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                target = self._target_snapshot()
                if target is not None:
                    try:
                        await target.router.shutdown()
                    except Exception as exc:  # pragma: no cover - defensive shutdown logging
                        print(f"[CONNOR] Application shutdown warning: {type(exc).__name__}: {exc}", flush=True)
                await send({"type": "lifespan.shutdown.complete"})
                return

    def _run_bootstrap(self, loop: asyncio.AbstractEventLoop) -> None:
        assert self._bootstrap is not None
        retry_delay = 15
        while True:
            try:
                self._bootstrap(loop)
                return
            except Exception as exc:  # keep the front door alive and retry transient DB/MCP failures
                self.set_failure(type(exc).__name__)
                print(
                    f"[CONNOR] Bootstrap stopped unexpectedly: {type(exc).__name__}: {exc}; "
                    f"retrying in {retry_delay}s.",
                    flush=True,
                )
                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, 60)

    async def __call__(self, scope, receive, send):
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope_type == "websocket":
            target = self._target_snapshot()
            if target is None:
                await send({"type": "websocket.close", "code": 1013, "reason": "CONNOR is starting"})
                return
            await target(scope, receive, send)
            return
        if scope_type != "http":
            return

        path = scope.get("path", "/")
        method = scope.get("method", "GET").upper()
        target = self._target_snapshot()

        # Render's configured health path stays green once this HTTP front
        # door is listening. Full agent readiness is exposed separately below.
        if path == "/health/ready":
            payload = {
                "status": "ready",
                "gateway": "ready",
                "agent_ready": target is not None,
            }
            await self._respond(send, 200, json.dumps(payload).encode(), headers=[(b"x-connor-agent-ready", b"true" if target else b"false")])
            return
        if path == "/health/live":
            await self._respond(send, 200, b'{"status":"ok"}')
            return
        if path == "/health/agent-ready":
            if target is None:
                await self._respond(send, 503, b'{"status":"starting"}', headers=[(b"retry-after", b"3")])
                return
            forwarded_scope = dict(scope)
            forwarded_scope["path"] = "/health/ready"
            forwarded_scope["raw_path"] = b"/health/ready"
            await target(forwarded_scope, receive, send)
            return
        if target is None:
            if method in {"GET", "HEAD"} and path in {"/", "/index.html"}:
                body = BOOT_HTML.encode("utf-8")
                await self._respond(send, 200, b"" if method == "HEAD" else body, "text/html; charset=utf-8")
            elif path == "/favicon.ico":
                await self._respond(send, 204, b"", "image/x-icon")
            else:
                await self._respond(send, 503, b'{"detail":"CONNOR is starting. Retry shortly."}', headers=[(b"retry-after", b"3")])
            return
        await target(scope, receive, send)

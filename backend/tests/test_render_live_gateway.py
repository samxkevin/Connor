from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.render_live.gateway import StartupGateway


async def call_asgi(app, path="/", method="GET"):
    sent = []
    received = False

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "method": method,
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [],
            "scheme": "http",
            "server": ("test", 80),
            "client": ("127.0.0.1", 1234),
            "root_path": "",
        },
        receive,
        send,
    )
    return sent


def response_body(messages):
    return b"".join(message.get("body", b"") for message in messages if message["type"] == "http.response.body")


def response_status(messages):
    return next(message["status"] for message in messages if message["type"] == "http.response.start")


def test_health_path_is_available_while_agent_boots():
    gateway = StartupGateway()
    messages = asyncio.run(call_asgi(gateway, "/health/ready"))
    assert response_status(messages) == 200
    payload = json.loads(response_body(messages))
    assert payload == {"status": "ready", "gateway": "ready", "agent_ready": False}


def test_root_returns_wait_page_instead_of_bad_gateway_during_boot():
    gateway = StartupGateway()
    messages = asyncio.run(call_asgi(gateway, "/"))
    assert response_status(messages) == 200
    assert b"CONNOR is waking up" in response_body(messages)
    assert b"/health/agent-ready" in response_body(messages)


def test_api_requests_receive_retryable_response_until_agent_ready():
    gateway = StartupGateway()
    messages = asyncio.run(call_asgi(gateway, "/api/ask", "POST"))
    assert response_status(messages) == 503
    assert any((b"retry-after", b"3") in message.get("headers", []) for message in messages)


def test_ready_application_receives_requests_unchanged():
    class EchoApp:
        async def __call__(self, scope, receive, send):
            body = scope["path"].encode()
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})

    gateway = StartupGateway()
    gateway.set_target(EchoApp())
    messages = asyncio.run(call_asgi(gateway, "/example"))
    assert response_status(messages) == 200
    assert response_body(messages) == b"/example"


def test_agent_readiness_routes_to_api_readiness_endpoint():
    class EchoApp:
        async def __call__(self, scope, receive, send):
            body = scope["path"].encode()
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})

    gateway = StartupGateway()
    gateway.set_target(EchoApp())
    messages = asyncio.run(call_asgi(gateway, "/health/agent-ready"))
    assert response_status(messages) == 200
    assert response_body(messages) == b"/health/ready"

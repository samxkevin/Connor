"""Official MCP Streamable HTTP client; tool calls are allowlisted and bounded."""
from __future__ import annotations
import asyncio, json
from contextlib import AsyncExitStack
import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from app.config import settings

ALLOWED_TOOLS = {"get_my_leave_balance", "get_my_it_assets", "create_helpdesk_ticket"}

def call_tool(name: str, arguments: dict) -> dict:
    if name not in ALLOWED_TOOLS:
        raise ValueError("Tool is not allowlisted")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object")
    async def run():
        async with AsyncExitStack() as stack:
            http = await stack.enter_async_context(httpx.AsyncClient(timeout=httpx.Timeout(10, connect=5)))
            read, write, _ = await stack.enter_async_context(
                streamable_http_client(settings.mcp_url, http_client=http)
            )
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            result = await session.call_tool(name, arguments)
            if result.isError:
                raise RuntimeError("MCP tool reported an execution failure")
            structured = getattr(result, "structuredContent", None)
            if isinstance(structured, dict):
                return structured
            for item in result.content:
                text = getattr(item, "text", None)
                if text:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict): return parsed
            raise RuntimeError("MCP tool returned no structured result")
    return asyncio.run(run())

def check_ready() -> bool:
    """Verify MCP initialization and allowlisted tools using the real protocol."""
    async def run():
        async with AsyncExitStack() as stack:
            http = await stack.enter_async_context(httpx.AsyncClient(timeout=httpx.Timeout(4, connect=2)))
            read, write, _ = await stack.enter_async_context(streamable_http_client(settings.mcp_url, http_client=http))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            tools = await session.list_tools()
            return ALLOWED_TOOLS.issubset({tool.name for tool in tools.tools})
    return asyncio.run(run())

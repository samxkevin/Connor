"""MCP protocol client used by the API agent; never executes tools locally."""
import asyncio, json
from contextlib import AsyncExitStack
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from app.config import settings

def call_tool(name: str, arguments: dict) -> dict:
    async def run():
        async with AsyncExitStack() as stack:
            read, write, _ = await stack.enter_async_context(streamablehttp_client(settings.mcp_url))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            result = await session.call_tool(name, arguments)
            for item in result.content:
                if getattr(item, "text", None):
                    try: return json.loads(item.text)
                    except json.JSONDecodeError: pass
            return {"error":"MCP tool returned no structured result"}
    return asyncio.run(run())

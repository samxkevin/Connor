"""Exercises the standalone MCP server over the actual Streamable HTTP protocol (no DB needed for discovery)."""
import asyncio, os, socket, subprocess, sys, time
from pathlib import Path
import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

BACKEND=Path(__file__).resolve().parents[1]
@pytest.fixture(scope='module')
def live_mcp_server():
    # The server's explicit host allowlist includes this local demonstration port.
    with socket.socket() as sock:
        try: sock.bind(('127.0.0.1',8001))
        except OSError: pytest.skip('MCP test port 8001 is already occupied')
    env=os.environ.copy(); env.update({'MCP_PORT':'8001','MCP_DEMO_EMPLOYEE_ID':'E102','DATABASE_URL':'postgresql://invalid:invalid@127.0.0.1:5432/connor'})
    process=subprocess.Popen([sys.executable,'-m','app.mcp.server'],cwd=BACKEND,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    url='http://127.0.0.1:8001/mcp'
    try:
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            if process.poll() is not None: pytest.fail('Standalone MCP server exited during startup')
            try:
                response=httpx.get(url,timeout=1)
                if response.status_code<500: break
            except httpx.HTTPError: time.sleep(.2)
        else: pytest.fail('MCP server did not open its Streamable HTTP endpoint')
        yield url
    finally:
        process.terminate()
        try: process.wait(timeout=5)
        except subprocess.TimeoutExpired: process.kill()

def test_actual_mcp_streamable_http_tool_discovery_and_schemas(live_mcp_server):
    async def inspect_tools():
        async with streamable_http_client(live_mcp_server) as (read,write,_):
            async with ClientSession(read,write) as session:
                await session.initialize()
                return await session.list_tools()
    tools=asyncio.run(inspect_tools()).tools
    schemas={tool.name:tool.inputSchema for tool in tools}
    assert set(schemas)=={'get_my_leave_balance','get_my_it_assets','create_helpdesk_ticket'}
    assert schemas['get_my_leave_balance'].get('properties',{})=={}
    assert 'employee_id' not in schemas['get_my_it_assets'].get('properties',{})
    assert 'summary' in schemas['create_helpdesk_ticket'].get('properties',{})

def test_mcp_client_blocks_unlisted_tool_before_network_call():
    from app.mcp.client import call_tool
    with pytest.raises(ValueError,match='allowlisted'):
        call_tool('execute_sql',{})

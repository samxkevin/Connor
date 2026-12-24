"""Real pgvector + separate MCP server integration. Enable with RUN_DB_INTEGRATION=1."""
from __future__ import annotations
import asyncio, hashlib, math, os, subprocess, sys, time
from pathlib import Path
import httpx
import psycopg
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from app.config import settings
from app.db.schema import initialize
from app.mcp.client import call_tool

pytestmark = pytest.mark.skipif(os.getenv('RUN_DB_INTEGRATION') != '1', reason='requires PostgreSQL/pgvector service')
BACKEND = Path(__file__).resolve().parents[2]

@pytest.fixture(scope='module')
def mcp_server():
    initialize()
    process = subprocess.Popen([sys.executable, '-m', 'app.mcp.server'], cwd=BACKEND, env=os.environ.copy(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 20
        ready = False
        while time.monotonic() < deadline:
            if process.poll() is not None: pytest.fail('MCP server exited before it accepted requests')
            try:
                response = httpx.get(settings.mcp_url, timeout=1)
                if response.status_code < 500: ready = True; break
            except httpx.HTTPError:
                time.sleep(.25)
        assert ready, 'MCP Streamable HTTP server did not become ready'
        yield
    finally:
        process.terminate()
        try: process.wait(timeout=5)
        except subprocess.TimeoutExpired: process.kill()

@pytest.mark.integration
def test_mcp_client_discovers_scoped_tools_and_calls_live_postgres(mcp_server):
    async def discover():
        async with streamable_http_client(settings.mcp_url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.list_tools()
    tools = asyncio.run(discover()).tools
    schemas = {tool.name: tool.inputSchema for tool in tools}
    assert set(schemas) == {'get_my_leave_balance','get_my_it_assets','create_helpdesk_ticket'}
    assert schemas['get_my_leave_balance'].get('properties', {}) == {}
    assert 'employee_id' not in schemas['get_my_it_assets'].get('properties', {})
    balance = call_tool('get_my_leave_balance', {})
    assert balance == {'found': True, 'leave_days': '12.5'}
    assets = call_tool('get_my_it_assets', {})
    assert assets['assets'] and 'Demo laptop' in assets['assets'][0]
    ticket = call_tool('create_helpdesk_ticket', {'summary':'CI integration: laptop issue; contact demo@example.com'})
    assert ticket['created'] is True and ticket['ticket_id'].startswith('CON-')
    with psycopg.connect(settings.database_url) as conn:
        row = conn.execute('SELECT employee_id, summary FROM helpdesk_tickets WHERE ticket_id=%s', (ticket['ticket_id'],)).fetchone()
        assert row == ('E102','CI integration: laptop issue; contact [REDACTED EMAIL]')
        conn.execute('DELETE FROM helpdesk_tickets WHERE ticket_id=%s', (ticket['ticket_id'],))
        conn.commit()

@pytest.mark.integration
def test_agent_routes_employee_query_through_real_mcp_server(mcp_server, monkeypatch):
    from app.agent.workflow import build_graph
    result=build_graph(mcp_call=call_tool).invoke({'question':'How many leave days does E102 have left?'})
    assert result['route']=='mcp' and result['answer'].startswith('Your remaining leave balance is 12.5 days')
    assert 'personal balance, not a policy rule' in result['answer']
    assert result.get('generation_path')=='mcp'
    # Exercise the actual FastAPI boundary through the real MCP client and Postgres service.
    from fastapi.testclient import TestClient
    from app.api import main as api
    monkeypatch.setattr(api, '_graph', lambda: build_graph(mcp_call=call_tool))
    response=TestClient(api.app).post('/api/ask', json={'question':'How many leave days does E102 have left?'})
    assert response.status_code==200
    assert response.json()['answer'].startswith('Your remaining leave balance is 12.5 days')
    assert response.json()['tools']==['get_my_leave_balance']
    assert response.json()['generation_path']=='mcp'

@pytest.mark.integration
def test_pgvector_ingestion_similarity_persistence_and_source_updates(tmp_path, monkeypatch):
    """Exercises real index add/update/remove semantics on a disposable database.

    Isolation contract: every destructive step (schema creation, indexing,
    drop) happens inside a throwaway database created for this test on the
    same server. The configured database and its active `policy_chunks` table
    are never dropped, recreated, or written. A before/after fingerprint of
    the active table's rows, indexes and sequence must be identical, and the
    disposable database must be gone when the test finishes.
    """
    import uuid

    from psycopg import conninfo

    import app.rag.service as rag

    def deterministic_vector(text: str) -> list[float]:
        vector=[0.0]*rag.EMBEDDING_DIMENSIONS
        for token in text.lower().split():
            digest=hashlib.sha256(token.encode()).digest(); index=int.from_bytes(digest[:4],'big')%len(vector)
            vector[index] += 1.0 if digest[4]&1 else -1.0
        norm=math.sqrt(sum(v*v for v in vector)) or 1.0
        return [v/norm for v in vector]
    monkeypatch.setattr(rag,'embed',deterministic_vector)

    active_url = settings.database_url

    def policy_fingerprint(url: str):
        """Rows + indexes + sequence of the active policy table, or 'absent'."""
        with psycopg.connect(url, connect_timeout=5) as conn:
            exists = conn.execute("SELECT to_regclass('policy_chunks') IS NOT NULL").fetchone()[0]
            if not exists:
                return ("absent",)
            rows = conn.execute("SELECT count(*), coalesce(max(id), 0) FROM policy_chunks").fetchone()
            indexes = tuple(
                tuple(record)
                for record in conn.execute(
                    "SELECT indexname, indexdef FROM pg_indexes "
                    "WHERE tablename = 'policy_chunks' ORDER BY indexname"
                ).fetchall()
            )
            sequence = conn.execute(
                "SELECT last_value, is_called FROM policy_chunks_id_seq"
            ).fetchone()
            return ("present", tuple(rows), indexes, tuple(sequence))

    def url_with_dbname(url: str, dbname: str) -> str:
        return conninfo.make_conninfo(**{**conninfo.conninfo_to_dict(url), "dbname": dbname})

    before = policy_fingerprint(active_url)
    admin_url = url_with_dbname(active_url, "postgres")
    itest_db = f"connor_itest_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(admin_url, autocommit=True, connect_timeout=5) as conn:
        conn.execute(f'CREATE DATABASE "{itest_db}"')
    try:
        itest_url = url_with_dbname(active_url, itest_db)
        # Mirror the notebook's database cell: the pgvector extension exists
        # cluster-wide and is enabled per database before indexing runs.
        with psycopg.connect(itest_url, autocommit=True, connect_timeout=5) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        monkeypatch.setattr(settings, "database_url", itest_url)
        folder=tmp_path/'policies'; folder.mkdir()
        (folder/'leave.md').write_text('# Leave policy\n## Annual leave\nEmployees may request annual leave in the portal.\n')
        (folder/'it.md').write_text('# IT guide\n## Password access\nUse the company password manager and enable multifactor authentication.\n')
        first=rag.index_policies(str(folder)); assert first==2
        assert rag.index_policies(str(folder))==2
        retrieved=rag.retrieve('annual leave request',threshold=.05)
        assert retrieved and retrieved[0]['source_path']=='leave.md' and retrieved[0]['section']=='Annual leave'
        (folder/'leave.md').write_text('# Leave policy\n## Annual leave\nRequests are filed through the updated leave portal.\n')
        (folder/'it.md').unlink()
        assert rag.index_policies(str(folder))==1
        with psycopg.connect(itest_url, connect_timeout=5) as conn:
            assert conn.execute('SELECT count(*) FROM policy_chunks').fetchone()[0]==1
            assert conn.execute("SELECT content_hash FROM policy_chunks WHERE source_path='leave.md'").fetchone()[0]
    finally:
        with psycopg.connect(admin_url, autocommit=True, connect_timeout=5) as conn:
            conn.execute(f'DROP DATABASE "{itest_db}" WITH (FORCE)')
    # The configured database's active policy table must be untouched:
    after = policy_fingerprint(active_url)
    assert after == before, "active policy index changed during the isolated integration test"
    # ...and the disposable database must be fully removed:
    with psycopg.connect(admin_url, connect_timeout=5) as conn:
        leftover = conn.execute("SELECT datname FROM pg_database WHERE datname = %s", (itest_db,)).fetchone()
    assert leftover is None, "disposable integration database was not dropped" 

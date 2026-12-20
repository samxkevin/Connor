"""Standalone MCP Streamable HTTP server; all employee tools are DB-backed and identity-scoped."""
from __future__ import annotations
import os, re, uuid
import psycopg
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from app.config import settings
from app.guardrails.policy import redact_pii

_default_allowed_hosts = ["mcp:8000", "localhost:8000", "127.0.0.1:8000", "127.0.0.1:8001", "localhost:8001"]
_allowed_hosts = sorted(set(_default_allowed_hosts + [host.strip() for host in os.getenv("MCP_ALLOWED_HOSTS", "").split(",") if host.strip()]))
mcp = FastMCP(
    "Connor employee services", json_response=True,
    host=os.getenv("MCP_HOST", "127.0.0.1"), port=int(os.getenv("MCP_PORT", "8001")),
    transport_security=TransportSecuritySettings(
        allowed_hosts=_allowed_hosts,
        allowed_origins=[],
    ),
)

def _employee() -> str:
    """Return only trusted service configuration; never accept employee identity as tool input."""
    employee = os.environ.get("MCP_DEMO_EMPLOYEE_ID", "").strip().upper()
    if not employee or not re.fullmatch(r"E\d{3,}", employee):
        raise RuntimeError("MCP demo identity is not configured")
    return employee

def _connect():
    return psycopg.connect(settings.database_url, connect_timeout=5, application_name="connor-mcp")

@mcp.tool()
def get_my_leave_balance() -> dict:
    """Return the configured authenticated demo employee's remaining leave days."""
    with _connect() as conn:
        conn.execute("SET LOCAL statement_timeout = '5000ms'")
        row = conn.execute("SELECT leave_days FROM employees WHERE employee_id = %s", (_employee(),)).fetchone()
    return {"found": bool(row), "leave_days": str(row[0]) if row else None}

@mcp.tool()
def get_my_it_assets() -> dict:
    """List assets assigned to the configured authenticated demo employee."""
    with _connect() as conn:
        conn.execute("SET LOCAL statement_timeout = '5000ms'")
        rows = conn.execute("SELECT asset FROM employee_assets WHERE employee_id = %s ORDER BY asset LIMIT 20", (_employee(),)).fetchall()
    return {"assets": [row[0] for row in rows]}

@mcp.tool()
def create_helpdesk_ticket(summary: str) -> dict:
    """Insert a mock ticket for the configured demo employee and return its generated ID."""
    if not isinstance(summary, str): return {"created": False, "error": "Summary must be text"}
    summary = " ".join(summary.split())
    if len(summary) < 8 or len(re.findall(r"[A-Za-z0-9]{2,}", summary)) < 2: return {"created": False, "error": "Describe the issue before creating a ticket"}
    if len(summary) > 300: return {"created": False, "error": "Summary must be 300 characters or fewer"}
    if re.search(r"\b(password|passcode|verification code|api key|secret)\s*[:=]", summary, re.I):
        return {"created": False, "error": "Do not include credentials in a ticket"}
    summary = redact_pii(summary)
    employee = _employee()
    ticket_id = "CON-" + uuid.uuid4().hex[:8].upper()
    with _connect() as conn:
        conn.execute("SET LOCAL statement_timeout = '5000ms'")
        conn.execute(
            "INSERT INTO helpdesk_tickets(ticket_id, employee_id, summary) VALUES (%s, %s, %s)",
            (ticket_id, employee, summary),
        )
        conn.commit()
    return {"created": True, "ticket_id": ticket_id}

if __name__ == "__main__":
    mcp.run(transport="streamable-http")

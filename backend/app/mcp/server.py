"""Independent MCP server. Exposes scoped tools only; employee identity is server-authenticated context."""
import os, uuid
import psycopg
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from app.config import settings

mcp = FastMCP("Connor employee services", json_response=True, host="0.0.0.0", transport_security=TransportSecuritySettings(allowed_hosts=["mcp:8000", "localhost:8000", "127.0.0.1:8000"], allowed_origins=[]))

def _employee() -> str:
    # Demo-only identity derived from the trusted process environment, never tool input.
    return os.environ.get("MCP_DEMO_EMPLOYEE_ID", settings.demo_employee_id)

@mcp.tool()
def get_my_leave_balance() -> dict:
    """Return the authenticated employee's remaining leave days."""
    with psycopg.connect(settings.database_url) as conn:
        row = conn.execute("SELECT leave_days FROM employees WHERE employee_id = %s", (_employee(),)).fetchone()
    return {"found": bool(row), "leave_days": str(row[0]) if row else None}

@mcp.tool()
def get_my_it_assets() -> dict:
    """List IT assets assigned to the authenticated employee."""
    with psycopg.connect(settings.database_url) as conn:
        rows = conn.execute("SELECT asset FROM employee_assets WHERE employee_id = %s", (_employee(),)).fetchall()
    return {"assets": [r[0] for r in rows]}

@mcp.tool()
def create_helpdesk_ticket(summary: str) -> dict:
    """Create a mock helpdesk ticket for the authenticated employee."""
    summary = summary.strip()[:300]
    if not summary: return {"created": False, "error": "Summary is required"}
    ticket_id = "CON-" + uuid.uuid4().hex[:8].upper()
    with psycopg.connect(settings.database_url) as conn:
        conn.execute("INSERT INTO helpdesk_tickets(ticket_id, employee_id, summary) VALUES (%s,%s,%s)", (ticket_id, _employee(), summary))
        conn.commit()
    return {"created": True, "ticket_id": ticket_id}

if __name__ == "__main__":
    mcp.run(transport="streamable-http")

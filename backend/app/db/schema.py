"""Idempotent synthetic demo schema initialization."""
import psycopg
from app.config import settings

def initialize() -> None:
    with psycopg.connect(settings.database_url) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE TABLE IF NOT EXISTS employees (employee_id text primary key, leave_days numeric not null)")
        conn.execute("CREATE TABLE IF NOT EXISTS employee_assets (id bigserial primary key, employee_id text references employees(employee_id), asset text not null)")
        conn.execute("CREATE TABLE IF NOT EXISTS helpdesk_tickets (ticket_id text primary key, employee_id text not null, summary text not null, created_at timestamptz default now())")
        conn.execute("INSERT INTO employees VALUES ('E102', 12.5), ('E103', 8) ON CONFLICT DO NOTHING")
        conn.execute("INSERT INTO employee_assets(employee_id,asset) SELECT 'E102','Demo laptop: LT-102' WHERE NOT EXISTS (SELECT 1 FROM employee_assets WHERE employee_id='E102')")
        conn.commit()

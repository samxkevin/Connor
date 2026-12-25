"""Render entrypoint for the lightweight, text-first CONNOR hosted demo.

This runs one FastAPI/Gradio web process plus the existing loopback-only MCP
server. Policy answers still use the existing LangGraph guardrails and
PostgreSQL/pgvector retrieval. Voice model dependencies are deliberately
disabled on the 512 MB free web instance.
"""
from __future__ import annotations

import atexit
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path[:0] = [str(ROOT), str(BACKEND)]

PORT = int(os.environ.get("PORT", "10000"))
os.environ["API_PORT"] = str(PORT)
os.environ.setdefault("EMBEDDING_BACKEND", "fastembed")
os.environ.setdefault("FASTEMBED_CACHE_PATH", str(ROOT / ".fastembed-cache"))
os.environ.setdefault("CONNOR_ENABLE_VOICE", "false")
os.environ.setdefault("LOCAL_LLM_MODEL", "")
os.environ.setdefault("MCP_HOST", "127.0.0.1")
os.environ.setdefault("MCP_PORT", "8001")
os.environ.setdefault("MCP_URL", "http://127.0.0.1:8001/mcp")
os.environ.setdefault("MCP_ALLOWED_HOSTS", "127.0.0.1:8001,localhost:8001")
os.environ.setdefault("DEMO_EMPLOYEE_ID", "E102")
os.environ.setdefault("MCP_DEMO_EMPLOYEE_ID", "E102")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def main() -> None:
    from app.db.schema import initialize
    from app.rag.service import index_policies
    from notebooks.runtime import LocalRuntime

    print("[CONNOR] Initializing PostgreSQL schema and synthetic demo records.", flush=True)
    initialize()
    indexed = index_policies()
    print(f"[CONNOR] Policy index ready ({indexed} chunks).", flush=True)

    runtime = LocalRuntime(ROOT)
    try:
        runtime.start_mcp()
        print("[CONNOR] MCP tool server ready on loopback.", flush=True)

        from app.main import app as api_app
        import gradio as gr
        from notebooks.connor_gradio_demo import ConnorGradioUI

        ui = ConnorGradioUI(api_url=f"http://127.0.0.1:{PORT}")
        ui.blocks.queue(default_concurrency_limit=1, max_size=20)

        # Mount Gradio at the root while retaining existing FastAPI routes,
        # including /api/ask and /health/ready.
        mounted_app = gr.mount_gradio_app(api_app, ui.blocks, path="/")
        mounted_app.add_event_handler("shutdown", ui.close)
        mounted_app.add_event_handler("shutdown", runtime.close)
        atexit.register(ui.close)
        atexit.register(runtime.close)

        import uvicorn

        print(
            f"[CONNOR] Serving Gradio + FastAPI on 0.0.0.0:{PORT}; "
            "MCP/Postgres remain private; voice is disabled on this free tier.",
            flush=True,
        )
        uvicorn.run(
            mounted_app,
            host="0.0.0.0",
            port=PORT,
            workers=1,
            proxy_headers=True,
            forwarded_allow_ips="*",
            log_level="info",
        )
    except Exception:
        runtime.close()
        raise


if __name__ == "__main__":
    main()

"""Render entrypoint for CONNOR's lightweight, text-first hosted demo.

The ASGI front door starts immediately so a cold request never waits behind
PostgreSQL migrations, policy indexing, or MCP startup. A background bootstrap
prepares the existing guarded FastAPI/Gradio application and publishes it only
when every required dependency is ready. Voice model dependencies remain
intentionally disabled on the 512 MB free web instance.
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
import traceback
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

from deploy.render_live.gateway import StartupGateway
from deploy.render_live.self_ping import start_self_ping


def bootstrap(gateway: StartupGateway, loop: asyncio.AbstractEventLoop) -> None:
    """Prepare the real app off the HTTP loop, then atomically expose it."""
    last_error: Exception | None = None
    for attempt in range(1, 4):
        runtime = None
        ui = None
        mounted_app = None
        startup_completed = False
        try:
            from app.db.schema import initialize
            from app.rag.service import index_policies
            from notebooks.runtime import LocalRuntime

            print(f"[CONNOR] Boot attempt {attempt}/3: initializing PostgreSQL schema.", flush=True)
            initialize()
            indexed = index_policies()
            print(f"[CONNOR] Policy index ready ({indexed} chunks).", flush=True)

            runtime = LocalRuntime(ROOT)
            runtime.start_mcp()
            print("[CONNOR] MCP tool server ready on loopback.", flush=True)

            from app.main import app as api_app
            import gradio as gr
            from notebooks.connor_gradio_demo import ConnorGradioUI

            ui = ConnorGradioUI(api_url=f"http://127.0.0.1:{PORT}")
            ui.blocks.queue(default_concurrency_limit=1, max_size=20)

            # Preserve all existing FastAPI routes, guarded workflows, and the
            # same Gradio UI. The gateway only changes how cold startup is served.
            mounted_app = gr.mount_gradio_app(api_app, ui.blocks, path="/")
            mounted_app.add_event_handler("shutdown", ui.close)
            mounted_app.add_event_handler("shutdown", runtime.close)

            # Gradio's mount registers FastAPI startup handlers (including its
            # queue). Run them on Uvicorn's event loop before publishing routes.
            future = asyncio.run_coroutine_threadsafe(mounted_app.router.startup(), loop)
            future.result(timeout=120)
            startup_completed = True
            gateway.set_target(mounted_app)
            start_self_ping()
            print("[CONNOR] Agent ready: Gradio, FastAPI, PostgreSQL, pgvector and MCP.", flush=True)
            return
        except Exception as exc:
            last_error = exc
            print(
                f"[CONNOR] Boot attempt {attempt}/3 failed: {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                flush=True,
            )
            if startup_completed and mounted_app is not None:
                try:
                    asyncio.run_coroutine_threadsafe(mounted_app.router.shutdown(), loop).result(timeout=20)
                except Exception:
                    pass
            elif ui is not None:
                try:
                    ui.close()
                except Exception:
                    pass
            if runtime is not None:
                try:
                    runtime.close()
                except Exception:
                    pass
            gateway.set_failure(type(exc).__name__)
            if attempt < 3:
                time.sleep(5 * attempt)
    raise RuntimeError(f"CONNOR bootstrap failed after three attempts: {type(last_error).__name__ if last_error else 'unknown'}") from last_error


def main() -> None:
    import uvicorn

    gateway: StartupGateway
    gateway = StartupGateway(bootstrap=lambda loop: bootstrap(gateway, loop))
    config = uvicorn.Config(
        gateway,
        host="0.0.0.0",
        port=PORT,
        workers=1,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level="info",
        access_log=True,
        lifespan="on",
    )
    print(f"[CONNOR] HTTP gateway binding to 0.0.0.0:{PORT} before dependency startup.", flush=True)
    uvicorn.Server(config).run()


if __name__ == "__main__":
    main()

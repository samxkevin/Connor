"""Public self-ping for keeping the Render Free demo active.

Render only counts inbound traffic toward its 15-minute idle timer. This worker
requests the service's public RENDER_EXTERNAL_URL, so the request re-enters via
Render's public edge instead of using localhost or Render's internal probe.
"""
from __future__ import annotations

import os
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

INTERVAL_SECONDS = 8 * 60
RETRY_SECONDS = 60
REQUEST_TIMEOUT_SECONDS = 20


def start_self_ping() -> threading.Thread | None:
    """Start the external self-ping loop on Render; no-op outside Render."""
    external_url = os.environ.get("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    if os.environ.get("RENDER", "").lower() != "true" or not external_url:
        return None

    ping_url = f"{external_url}/health/ready"

    def run() -> None:
        while True:
            time.sleep(INTERVAL_SECONDS)
            request = Request(
                ping_url,
                headers={
                    "User-Agent": "CONNOR-Render-Free-Self-Ping/1.0",
                    "Cache-Control": "no-cache",
                },
                method="GET",
            )
            try:
                with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                    status = response.status
                    response.read(1024)
                if status != 200:
                    raise RuntimeError(f"self-ping returned HTTP {status}")
                print(
                    f"[CONNOR] Public self-ping succeeded (HTTP {status}); "
                    f"next ping in {INTERVAL_SECONDS // 60} minutes.",
                    flush=True,
                )
            except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as exc:
                print(
                    f"[CONNOR] Public self-ping failed: {type(exc).__name__}: {exc}; "
                    f"retrying in {RETRY_SECONDS}s.",
                    flush=True,
                )
                time.sleep(RETRY_SECONDS)

    thread = threading.Thread(target=run, name="connor-public-self-ping", daemon=True)
    thread.start()
    print(
        f"[CONNOR] Public self-ping enabled via RENDER_EXTERNAL_URL every "
        f"{INTERVAL_SECONDS // 60} minutes.",
        flush=True,
    )
    return thread

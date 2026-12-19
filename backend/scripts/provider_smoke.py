"""Dispatcher for the opt-in, real-service RAG/Claude and audio-provider checks.

This intentionally performs no credential-presence-only PASS. Choose the actual RAG
runtime plus Claude test, or submit a human-recorded clip through the actual /api/voice
handler. Each underlying script requires explicit live-test and cost opt-ins.
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--mode", choices=("rag", "voice"), required=True)
p.add_argument("--audio", type=Path, help="Required for --mode voice; a short human-recorded clip")
p.add_argument("--output", type=Path, default=Path("/tmp/connor-voice-response.mp3"))
p.add_argument("--confirm-costs", action="store_true")
a = p.parse_args()
if os.getenv("CONNOR_LIVE_PROVIDER_TESTS") != "1" or not a.confirm_costs:
    raise SystemExit("Opt-in required: set CONNOR_LIVE_PROVIDER_TESTS=1 and pass --confirm-costs")
script = ROOT / "backend" / "scripts" / ("runtime_rag_smoke.py" if a.mode == "rag" else "voice_smoke.py")
if a.mode == "voice" and not a.audio:
    raise SystemExit("--mode voice requires --audio with a human-recorded question")
cmd = [sys.executable, str(script)]
if a.mode == "voice":
    cmd += ["--audio", str(a.audio), "--output", str(a.output)]
cmd += ["--confirm-costs"]
raise SystemExit(subprocess.run(cmd, cwd=ROOT, check=False).returncode)

"""Small dispatcher for no-credential local RAG and microphone acceptance checks."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=("rag", "voice"), required=True)
parser.add_argument("--audio", type=Path, help="Required for voice mode")
parser.add_argument("--output", type=Path, default=Path("/tmp/connor-local-voice-response.wav"))
args = parser.parse_args()

script = ROOT / "backend" / "scripts" / (
    "runtime_rag_smoke.py" if args.mode == "rag" else "voice_smoke.py"
)
command = [sys.executable, str(script)]
if args.mode == "voice":
    if args.audio is None:
        raise SystemExit("--mode voice requires --audio with a human-recorded question.")
    command.extend(["--audio", str(args.audio), "--output", str(args.output)])
raise SystemExit(subprocess.run(command, cwd=ROOT, check=False).returncode)

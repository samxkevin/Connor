"""Opt-in actual STT -> shared FastAPI/LangGraph -> redaction -> TTS check.

Supply a short, human-recorded microphone clip. The script calls the real /api/voice
handler using OpenAI and the configured backend/RAG providers, writes only the returned
synthetic-demo speech bytes to a local MP3 for manual playback, and never prints audio,
transcript or credentials. This cannot access a microphone itself; record the clip in
the browser/Gradio UI for true device-level acceptance.
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--audio", type=Path, required=True, help="Human-recorded supported-format question (max 2 MiB recommended)")
parser.add_argument("--output", type=Path, default=Path("/tmp/connor-voice-response.mp3"), help="Local response audio path for manual playback")
parser.add_argument("--confirm-costs", action="store_true", help="Confirm OpenAI STT/TTS and configured LLM calls may incur charges")
args = parser.parse_args()
if os.getenv("CONNOR_LIVE_PROVIDER_TESTS") != "1" or not args.confirm_costs:
    raise SystemExit("Opt-in required: set CONNOR_LIVE_PROVIDER_TESTS=1 and pass --confirm-costs")
if not args.audio.is_file() or args.audio.stat().st_size > 2 * 1024 * 1024:
    raise SystemExit("Provide a human-recorded audio file of at most 2 MiB")

from app.config import settings
if not settings.openai_api_key:
    raise SystemExit("OPENAI_API_KEY is absent; actual Whisper and TTS calls cannot run")

from fastapi.testclient import TestClient
from app.api.main import app
from app.guardrails.policy import redact_pii

mime_by_suffix = {".wav":"audio/wav", ".mp3":"audio/mpeg", ".webm":"audio/webm", ".mp4":"audio/mp4"}
mime = mime_by_suffix.get(args.audio.suffix.lower())
if not mime:
    raise SystemExit("Use a .wav, .mp3, .webm or .mp4 recording")
headers = {"Authorization": f"Bearer {settings.demo_access_token}"} if settings.demo_access_token else {}
with args.audio.open("rb") as stream, TestClient(app) as client:
    response = client.post("/api/voice", headers=headers, files={"file": ("question" + args.audio.suffix.lower(), stream, mime)})
if response.status_code != 200:
    raise SystemExit(f"Actual /api/voice returned HTTP {response.status_code}; provider/error details intentionally withheld")
result = response.json()
if not isinstance(result.get("transcript"), str) or not result["transcript"].strip():
    raise SystemExit("Whisper returned no usable transcript")
if not isinstance(result.get("answer"), str) or not result["answer"].strip() or not result.get("audio_base64"):
    raise SystemExit("Shared guarded workflow or TTS returned incomplete data")
if redact_pii(result["transcript"]) != result["transcript"] or redact_pii(result["answer"]) != result["answer"]:
    raise SystemExit("Returned transcript/answer contains a value detectable by the current PII redactor")
import base64
speech = base64.b64decode(result["audio_base64"], validate=True)
if len(speech) < 4 or not (speech.startswith(b"ID3") or speech[0] == 0xFF):
    raise SystemExit("OpenAI TTS response does not resemble MP3")
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_bytes(speech)
print(f"PASS actual /api/voice: status=200, transcription_received=yes, route={result.get('route')}, refusal={result.get('refusal')}, citations={len(result.get('citations', []))}, tools={result.get('tools', [])}")
print(f"PASS actual OpenAI TTS: {len(speech)} MP3 bytes saved locally for manual playback at {args.output}")
print("Transcript and answer omitted from output; confirm hearing the intended reply before recording acceptance evidence.")

"""Opt-in paid-provider smoke test. Requires an operator-supplied short audio sample."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

# Allow `python backend/scripts/provider_smoke.py` from repo root.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--audio", type=Path, help="Short speech sample in a supported audio format")
parser.add_argument("--confirm-costs", action="store_true", help="Confirm this can incur provider charges")
args = parser.parse_args()
if os.getenv("CONNOR_LIVE_PROVIDER_TESTS") != "1" or not args.confirm_costs:
    raise SystemExit("Opt-in required: set CONNOR_LIVE_PROVIDER_TESTS=1 and pass --confirm-costs")

from app.config import settings
from app.agent.workflow import _llm_answer
from app.guardrails.policy import redact_pii

if not settings.anthropic_api_key and not settings.openai_api_key:
    raise SystemExit("No server-side text provider key configured; text provider was not tested")
provider = "anthropic" if settings.anthropic_api_key else "openai"
model = settings.anthropic_model if provider == "anthropic" else settings.openai_model
text = _llm_answer("State that this is a CONNOR provider smoke check.", [{"title":"Smoke test","section":"Synthetic","content":"CONNOR is the name of this workplace assistant."}])
if not text.strip():
    raise SystemExit(f"{provider} model {model!r} returned no text")
print(f"PASS text generation: provider={provider}, configured_model={model}")

if not settings.openai_api_key:
    raise SystemExit("Text provider passed; OpenAI key absent, so STT/TTS checks were not run")
if not args.audio:
    raise SystemExit("Text provider passed; supply --audio to test OpenAI STT/TTS")
if not args.audio.is_file() or args.audio.stat().st_size > 2 * 1024 * 1024:
    raise SystemExit("Audio sample must exist and be at most 2 MiB")
from openai import OpenAI
client = OpenAI(api_key=settings.openai_api_key, timeout=30, max_retries=0)
with args.audio.open("rb") as fh:
    transcription = client.audio.transcriptions.create(model="whisper-1", file=fh)
transcript = transcription.text.strip()
if not transcript:
    raise SystemExit("OpenAI STT returned an empty transcript")
print("PASS OpenAI STT: nonempty transcript received (content withheld)")

# The same guarded graph path as production voice; TTS receives only the redacted result.
from app.api.main import AskRequest, ask
answer = ask(AskRequest(question=transcript))
safe = redact_pii(answer.answer)[:350]
if safe != redact_pii(safe):
    raise SystemExit("Redaction verification failed")
audio = client.audio.speech.create(model="tts-1", voice="alloy", input=safe, response_format="mp3")
content = audio.content
if len(content) < 4 or not (content[:3] == b"ID3" or content[0] == 0xFF):
    raise SystemExit("TTS response did not resemble MP3 audio")
print(f"PASS OpenAI TTS: playable MP3 signature and {len(content)} bytes; input was final redacted answer")

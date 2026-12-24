"""Exercise local microphone-file STT, the guarded graph, redaction and local TTS."""
from __future__ import annotations

import argparse
import base64
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--audio", type=Path, required=True, help="Human-recorded WAV, MP3, WebM or MP4 question")
parser.add_argument("--output", type=Path, default=Path("/tmp/connor-local-voice-response.wav"))
args = parser.parse_args()

if not args.audio.is_file() or args.audio.stat().st_size > 20 * 1024 * 1024:
    raise SystemExit("Provide an existing audio file no larger than 20 MiB.")
mime_by_suffix = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
}
mime = mime_by_suffix.get(args.audio.suffix.lower())
if mime is None:
    raise SystemExit("Use a WAV, MP3, WebM or MP4 recording.")

from fastapi.testclient import TestClient
from app.api.main import app
from app.guardrails.policy import redact_pii

with args.audio.open("rb") as audio_file, TestClient(app) as client:
    response = client.post(
        "/api/voice",
        files={"file": (args.audio.name, audio_file, mime)},
    )
if response.status_code != 200:
    raise SystemExit(f"Local /api/voice returned HTTP {response.status_code}; inspect the local model and service logs.")
result = response.json()
if not isinstance(result.get("transcript"), str) or not result["transcript"].strip():
    raise SystemExit("Local speech recognition returned no usable transcript.")
if not isinstance(result.get("answer"), str) or not result["answer"].strip():
    raise SystemExit("The guarded response workflow returned no answer.")
if redact_pii(result["transcript"]) != result["transcript"]:
    raise SystemExit("The returned transcript contains text that the current PII redactor detects.")
if redact_pii(result["answer"]) != result["answer"]:
    raise SystemExit("The returned answer contains text that the current PII redactor detects.")
if result.get("audio_mime_type") != "audio/wav" or not result.get("audio_base64"):
    raise SystemExit("Local TTS did not return WAV audio.")
speech = base64.b64decode(result["audio_base64"], validate=True)
if not speech.startswith(b"RIFF") or b"WAVE" not in speech[:16]:
    raise SystemExit("Local TTS response is not a WAV file.")
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_bytes(speech)
print({
    "status": "PASS",
    "transcript_received": True,
    "route": result.get("route"),
    "citations": len(result.get("citations", [])),
    "tools": result.get("tools", []),
    "wav_bytes": len(speech),
    "playback_path": str(args.output),
})
print("Play the returned WAV and manually verify that the spoken response is intelligible.")

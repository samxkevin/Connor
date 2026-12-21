"""Bounded, serialized browser voice sessions for the notebook Gradio app.

The browser posts raw MediaRecorder bytes to same-origin Gradio routes. This
adapter validates the received container/audio samples and then forwards the
utterance to Connor's existing guarded FastAPI /api/voice endpoint.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
import uuid
from typing import Any, Callable

MAX_RAW_AUDIO_BYTES = 3 * 1024 * 1024
MAX_AUDIO_SECONDS = 25
SUPPORTED_MIME_TYPES = {"audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg", "audio/wav", "audio/x-wav"}
SESSION_TTL_SECONDS = 60 * 60


def _sniff_mime(raw: bytes, supplied: str) -> str:
    supplied = (supplied or "").split(";", 1)[0].strip().lower()
    if supplied in SUPPORTED_MIME_TYPES:
        return "audio/wav" if supplied == "audio/x-wav" else supplied
    if supplied not in {"", "application/octet-stream"}:
        raise ValueError("This browser audio format is unsupported. Try another browser or the upload fallback.")
    if raw.startswith(b"RIFF") and raw[8:12] == b"WAVE": return "audio/wav"
    if raw.startswith(b"OggS"): return "audio/ogg"
    if raw.startswith(bytes.fromhex("1a45dfa3")): return "audio/webm"
    if len(raw) > 12 and raw[4:8] == b"ftyp": return "audio/mp4"
    if raw.startswith(b"ID3") or raw[:2] in {bytes.fromhex("fffb"), bytes.fromhex("fff3"), bytes.fromhex("fff2")}: return "audio/mpeg"
    raise ValueError("The browser audio format could not be identified; use the recorded-audio fallback.")


@dataclass
class VoiceSession:
    session_id: str
    created_at: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)
    completed_turns: set[str] = field(default_factory=set)
    transcript: list[dict[str, str]] = field(default_factory=list)


class VoiceSessionStore:
    """Session IDs are unguessable, turn IDs are de-duplicated and work is serialized."""

    def __init__(self, *, decoder: Callable[[bytes], Any] | None = None,
                 turn_handler: Callable[[bytes, str, str, list[dict[str, str]]], dict] | None = None,
                 confirm_handler: Callable[[str, list[dict[str, str]]], dict] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.decoder = decoder
        self.turn_handler = turn_handler
        self.confirm_handler = confirm_handler
        self.clock = clock
        self._sessions: dict[str, VoiceSession] = {}
        self._lock = threading.RLock()
        self._inference_lock = threading.Lock()

    def _expire(self) -> None:
        now = self.clock()
        for key in [key for key, value in self._sessions.items() if now - value.last_seen > SESSION_TTL_SECONDS]:
            self._sessions.pop(key, None)

    def create(self) -> str:
        with self._lock:
            self._expire()
            if len(self._sessions) >= 128:
                raise RuntimeError("Voice service is at capacity; end an existing session and retry.")
            session_id = uuid.uuid4().hex + uuid.uuid4().hex[:16]
            self._sessions[session_id] = VoiceSession(session_id)
            return session_id

    def end(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def process(self, session_id: str, turn_id: str, raw: bytes, mime_type: str) -> dict:
        with self._lock:
            self._expire()
            session = self._sessions.get(session_id)
        if session is None:
            raise ValueError("Voice session expired. Start a new session.")
        if not turn_id or len(turn_id) > 80:
            raise ValueError("Voice turn identifier is invalid.")
        mime_type = _sniff_mime(raw, mime_type)
        if not isinstance(raw, bytes) or len(raw) < 128:
            raise ValueError("The browser sent an empty or incomplete audio recording; please try again.")
        if len(raw) > MAX_RAW_AUDIO_BYTES:
            raise ValueError("That utterance is too large. Please speak in shorter turns.")
        with session.lock:
            if turn_id in session.completed_turns:
                raise ValueError("This voice turn was already processed; continue speaking for the next turn.")
            session.last_seen = self.clock()
            if self.decoder is None:
                from app.voice.local import decode_audio
                decoded = decode_audio(raw)
            else:
                decoded = self.decoder(raw)
            samples = getattr(decoded, "size", None)
            if samples is not None and samples / 16000 > MAX_AUDIO_SECONDS:
                raise ValueError(f"Voice turns are limited to {MAX_AUDIO_SECONDS} seconds.")
            if self.turn_handler is None:
                raise RuntimeError("Voice processing is not configured.")
            context = [dict(turn) for turn in session.transcript[-6:]]
            with self._inference_lock:
                result = self.turn_handler(raw, mime_type, turn_id, context)
            if not isinstance(result, dict):
                raise RuntimeError("Voice service returned an invalid response.")
            session.completed_turns.add(turn_id)
            session.completed_turns = set(list(session.completed_turns)[-128:])
            if not result.get("needs_confirmation"):
                # A held (low-confidence) transcript is not committed to the
                # conversation until the user confirms it; nothing is appended.
                transcript = result.get("transcript")
                answer = result.get("answer")
                if isinstance(transcript, str) and transcript.strip():
                    session.transcript.append({"role": "user", "content": transcript[:2000]})
                if isinstance(answer, str) and answer.strip():
                    session.transcript.append({"role": "assistant", "content": answer[:2000]})
                session.transcript = session.transcript[-24:]
            result["received_audio_bytes"] = len(raw)
            result["turn_id"] = turn_id
            result["session_id"] = session_id
            return result

    def confirm(self, session_id: str, transcript: str) -> dict:
        """Run a user-confirmed transcript through the text turn handler.

        Used when ASR reported low confidence: the exact recognized text is
        re-submitted only after an explicit Confirm action (never silently).
        """
        if not isinstance(transcript, str) or not transcript.strip() or len(transcript) > 2000:
            raise ValueError("Confirmed transcript is invalid.")
        text = transcript.strip()
        with self._lock:
            self._expire()
            session = self._sessions.get(session_id)
        if session is None:
            raise ValueError("Voice session expired. Start a new session.")
        with session.lock:
            session.last_seen = self.clock()
            if self.confirm_handler is None:
                raise RuntimeError("Voice confirmation is not configured.")
            context = [dict(turn) for turn in session.transcript[-6:]]
            with self._inference_lock:
                result = self.confirm_handler(text, context)
            if not isinstance(result, dict):
                raise TypeError("Voice service returned an invalid response.")
            answer = result.get("answer")
            session.transcript.append({"role": "user", "content": text[:2000]})
            if isinstance(answer, str) and answer.strip():
                session.transcript.append({"role": "assistant", "content": answer[:2000]})
            session.transcript = session.transcript[-24:]
            result.setdefault("transcript", text)
            result["session_id"] = session_id
            result.setdefault("turn_id", "confirm")
            return result

    def close(self) -> None:
        """Drop all conversation records when the notebook-managed UI is closed."""
        with self._lock:
            self._sessions.clear()

    def session_count(self) -> int:
        with self._lock:
            self._expire()
            return len(self._sessions)

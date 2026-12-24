"""Bounded, serialized browser voice sessions for the notebook Gradio app.

The browser posts raw MediaRecorder bytes to same-origin Gradio routes. This
adapter validates the received container/audio samples and then forwards the
utterance to Connor's existing guarded FastAPI /api/voice endpoint.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import re
import threading
import time
import uuid
from typing import Any, Callable

MAX_RAW_AUDIO_BYTES = 3 * 1024 * 1024
MAX_AUDIO_SECONDS = 25
SUPPORTED_MIME_TYPES = {"audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg", "audio/wav", "audio/x-wav"}
SESSION_TTL_SECONDS = 60 * 60


def _normalized_for_echo(text: str) -> str:
    """Lowercase, punctuation-free form used for echo comparison."""
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def is_echoed_reply(last_assistant: str, transcript: str) -> bool:
    """True when the recognized text is (nearly) CONNOR's own spoken reply.

    Second line of defense behind the browser echo gate: if TTS output leaks
    into the microphone, ASR transcribes Connor's words, and that must never be
    committed or answered as user speech. Short, unrelated transcripts pass
    through untouched so a legitimate question is never swallowed.
    """
    t = _normalized_for_echo(transcript)
    a = _normalized_for_echo(last_assistant)
    if len(t) < 12 or len(a) < 12:
        return False
    if t == a:
        return True
    ratio = difflib.SequenceMatcher(None, t, a).ratio()
    if ratio >= 0.85:
        return True
    # A captured fragment of the reply: long enough to be reply audio, not a
    # short phrase the user may legitimately repeat back.
    return bool((t in a or a in t) and len(t) >= max(24, int(0.45 * len(a))))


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


class RecoverableVoiceError(ValueError):
    """Transcription or audio segment failure that must NOT terminate the session."""

    def __init__(self, message: str, error_code: str = "unintelligible"):
        super().__init__(message)
        self.error_code = error_code
        self.recoverable = True


class SessionExpiredError(ValueError):
    """Session does not exist or has expired."""

    def __init__(self, message: str = "Voice session expired. Start a new session."):
        super().__init__(message)
        self.error_code = "session_expired"
        self.recoverable = False


def classify_voice_error(message: str) -> tuple[str, bool, str]:
    """Return (error_code, recoverable, friendly_message) for a voice error string."""
    lower = (message or "").lower()
    if "expired" in lower and "session" in lower:
        return "session_expired", False, "Voice session expired. Start a new session."
    if "heard my own" in lower or "own reply" in lower:
        return "echoed_reply", True, "I may have heard my own reply. Please say that again."
    if "already processed" in lower:
        return "duplicate_turn", True, "That utterance was already processed. Listening again."
    if "too short" in lower or "incomplete audio" in lower or "empty audio" in lower:
        return "too_short", True, "I did not hear enough speech. Please try again."
    if "no speech" in lower or "silent" in lower or "no audio stream" in lower or "no decodable" in lower:
        return "no_speech", True, "I did not hear any speech. Please try again."
    if (
        "could not understand" in lower
        or "could not be transcribed" in lower
        or "unintelligible" in lower
        or "empty or oversized" in lower
        or "empty transcript" in lower
    ):
        return "unintelligible", True, "I could not understand that. Please try again."
    if "format" in lower or "decode" in lower or "non-finite" in lower:
        return "invalid_audio", True, "That audio recording could not be processed. Please try speaking again."
    if "too large" in lower or "duration limit" in lower or "limited to" in lower:
        return "too_long", True, "That turn was too long. Please try a shorter question."
    if "unavailable" in lower or "http 503" in lower or "http 502" in lower:
        return "server_error", True, "Voice processing is temporarily unavailable. You can try speaking again or use text chat."
    return "unintelligible", True, "I could not understand that. Please try again."


@dataclass
class VoiceSession:
    session_id: str
    created_at: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)
    completed_turns: set[str] = field(default_factory=set)
    transcript: list[dict[str, str]] = field(default_factory=list)
    intro_seeded: bool = False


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

    def exists(self, session_id: str) -> bool:
        with self._lock:
            self._expire()
            return session_id in self._sessions

    def seed_intro(self, session_id: str, intro_text: str) -> bool:
        """Record the assistant introduction exactly once per voice session."""
        with self._lock:
            self._expire()
            session = self._sessions.get(session_id)
        if session is None:
            raise SessionExpiredError()
        with session.lock:
            session.last_seen = self.clock()
            if session.intro_seeded:
                return False
            if isinstance(intro_text, str) and intro_text.strip():
                session.transcript.append({"role": "assistant", "content": intro_text.strip()[:1000]})
                session.transcript = session.transcript[-24:]
            session.intro_seeded = True
            return True

    def end(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def process(self, session_id: str, turn_id: str, raw: bytes, mime_type: str) -> dict:
        with self._lock:
            self._expire()
            session = self._sessions.get(session_id)
        if session is None:
            raise SessionExpiredError()
        if not turn_id or len(turn_id) > 80:
            raise RecoverableVoiceError("Voice turn identifier is invalid.", "invalid_turn")
        try:
            mime_type = _sniff_mime(raw, mime_type)
        except ValueError as exc:
            raise RecoverableVoiceError(str(exc), "invalid_audio") from None
        if not isinstance(raw, bytes) or len(raw) < 128:
            raise RecoverableVoiceError(
                "The browser sent an empty or incomplete audio recording; please try again.",
                "too_short",
            )
        if len(raw) > MAX_RAW_AUDIO_BYTES:
            raise RecoverableVoiceError(
                "That utterance is too large. Please speak in shorter turns.",
                "too_long",
            )
        with session.lock:
            if turn_id in session.completed_turns:
                raise RecoverableVoiceError(
                    "This voice turn was already processed; continue speaking for the next turn.",
                    "duplicate_turn",
                )
            session.last_seen = self.clock()
            try:
                if self.decoder is None:
                    from app.voice.local import decode_audio
                    decoded = decode_audio(raw)
                else:
                    decoded = self.decoder(raw)
            except ValueError as exc:
                code, _rec, _friendly = classify_voice_error(str(exc))
                raise RecoverableVoiceError(str(exc), code) from None
            samples = getattr(decoded, "size", None)
            if samples is not None and samples / 16000 > MAX_AUDIO_SECONDS:
                raise RecoverableVoiceError(
                    f"Voice turns are limited to {MAX_AUDIO_SECONDS} seconds.",
                    "too_long",
                )
            if self.turn_handler is None:
                raise RuntimeError("Voice processing is not configured.")
            context = [dict(turn) for turn in session.transcript[-6:]]
            try:
                with self._inference_lock:
                    result = self.turn_handler(raw, mime_type, turn_id, context)
            except ValueError as exc:
                code, _rec, _friendly = classify_voice_error(str(exc))
                raise RecoverableVoiceError(str(exc), code) from None
            if not isinstance(result, dict):
                raise RuntimeError("Voice service returned an invalid response.")
            if not result.get("needs_confirmation"):
                recognized = result.get("transcript")
                last_assistant = next(
                    (
                        turn.get("content", "")
                        for turn in reversed(session.transcript)
                        if turn.get("role") == "assistant"
                    ),
                    "",
                )
                if isinstance(recognized, str) and is_echoed_reply(last_assistant, recognized):
                    # ASR captured Connor's own TTS output: recoverable, never
                    # committed to the conversation, never answered.
                    raise RecoverableVoiceError(
                        "I heard my own reply rather than new speech. Please say that again.",
                        "echoed_reply",
                    )
            session.completed_turns.add(turn_id)
            session.completed_turns = set(list(session.completed_turns)[-128:])
            if not result.get("needs_confirmation"):
                # A held (low-confidence) transcript is not committed to the
                # conversation until the user confirms it; nothing is appended.
                transcript = result.get("transcript")
                answer = result.get("answer")
                if isinstance(transcript, str) and transcript.strip():
                    session.transcript.append({"role": "user", "content": transcript[:1000]})
                if isinstance(answer, str) and answer.strip():
                    session.transcript.append({"role": "assistant", "content": answer[:1000]})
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
            raise RecoverableVoiceError("Confirmed transcript is invalid.", "invalid_transcript")
        text = transcript.strip()
        with self._lock:
            self._expire()
            session = self._sessions.get(session_id)
        if session is None:
            raise SessionExpiredError()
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
            session.transcript.append({"role": "user", "content": text[:1000]})
            if isinstance(answer, str) and answer.strip():
                session.transcript.append({"role": "assistant", "content": answer[:1000]})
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

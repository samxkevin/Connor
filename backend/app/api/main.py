"""Public HTTP boundary. Employee identity is backend configuration for this demo only."""
from __future__ import annotations
import base64
import hmac
import json
import logging
import time
import threading
from collections import defaultdict, deque
from functools import lru_cache
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from app.config import settings
from app.agent.workflow import build_graph
from app.mcp.client import call_tool
from app.guardrails.policy import redact_pii

MAX_AUDIO_BYTES = 20 * 1024 * 1024
ALLOWED_AUDIO_TYPES = {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/webm", "audio/ogg", "audio/mp4"}
# Segment-average log-probability below this marks a transcript as ambiguous:
# the turn is held for explicit confirmation and never auto-submitted to the
# workflow or spoken. -1.1 keeps confident speech (typically > -0.6) flowing
# while catching mumbled/hallucinated recognitions.
CONFIRM_MIN_AVG_LOGPROB = -1.1
logger = logging.getLogger("connor.api")

app = FastAPI(title="CONNOR Helpdesk API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
    allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Authorization"],
)

class ConversationTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=1000)

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    context: list[ConversationTurn] = Field(default_factory=list, max_length=6)

class Citation(BaseModel):
    title: str
    section: str
    source_path: str = ""

class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    route: str
    refusal: bool
    tools: list[str] = Field(default_factory=list)
    generation_error: str | None = None
    # Which subsystem produced the reply: local_llm | extractive | mcp |
    # conversational | retrieval | guardrail | local. Honest diagnostics only;
    # never implies remote inference.
    generation_path: str | None = None
    # For conversational turns: which backend actually answered —
    # local_llm (the configured instruction model) or deterministic
    # (the built-in reply used when the local model is unavailable).
    generation_detail: str | None = None

@lru_cache(maxsize=1)
def _graph():
    return build_graph(mcp_call=call_tool)

_request_times: dict[str, deque[float]] = defaultdict(deque)

@app.middleware("http")
async def protect_demo_endpoints(request: Request, call_next):
    if request.method == "POST" and request.url.path in {"/api/ask", "/api/voice", "/api/tts"}:
        # Optional demo gate only; it is not employee authentication. Compare in constant time.
        configured = settings.demo_access_token
        supplied = request.headers.get("authorization", "")
        if configured and (not supplied.startswith("Bearer ") or not hmac.compare_digest(supplied[7:], configured)):
            return JSONResponse({"detail": "Demo access is not authorized"}, status_code=401)
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "A valid Content-Length is required"}, status_code=411)
        limit = MAX_AUDIO_BYTES + 1024 * 1024 if request.url.path == "/api/voice" else 32 * 1024
        if int(length) > limit:
            return JSONResponse({"detail": "Request exceeds the upload limit"}, status_code=413)
        peer = request.client.host if request.client else "unknown"
        now = time.monotonic()
        window = _request_times[peer]
        while window and window[0] <= now - 60:
            window.popleft()
        if len(window) >= max(1, settings.demo_rate_limit_per_minute):
            return JSONResponse({"detail": "Demo request limit reached; try again shortly"}, status_code=429, headers={"Retry-After":"60"})
        window.append(now)
    return await call_next(request)

@app.get("/health/live")
def liveness():
    return {"status": "ok"}

@app.get("/health/ready")
def readiness():
    """Readiness requires initialized DB schema and the separately hosted MCP tool surface."""
    try:
        import psycopg
        from app.mcp.client import check_ready
        with psycopg.connect(settings.database_url, connect_timeout=2) as conn:
            conn.execute("SELECT 1 FROM policy_chunks LIMIT 1")
        if not check_ready():
            raise RuntimeError("MCP tools are unavailable")
        # Expose generation mode presence (never credentials) so notebook
        # startup can reject/restart an API process inherited from a
        # remote-provider run of this demo.
        return {
            "status": "ready",
            "answer_generation": "local",
            "remote_inference": False,
            "generation_diagnostics": True,
            "answer_prompt_version": "grounded-local-v3",
        }
    except Exception:
        raise HTTPException(status_code=503, detail="Required helpdesk dependencies are not ready") from None

# Backward-compatible liveness alias.
@app.get("/health")
def health():
    return liveness()


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


@app.post("/api/tts")
def tts(body: TTSRequest):
    """Synthesize redacted text with the local Kokoro pipeline (zero cost, no cloud).

    Used by the UI for the one-click spoken introduction and for any playback
    retry; never accepts credentials and never reaches a remote TTS service.
    """
    from app.voice.local import synthesize_wav

    safe_text = redact_pii(body.text.strip())
    if not safe_text:
        raise HTTPException(status_code=422, detail="Text is empty after redaction")
    try:
        audio = synthesize_wav(safe_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Local speech synthesis is unavailable. The introduction can still be read in the chat.",
        ) from None
    return {
        "audio_base64": base64.b64encode(audio).decode("ascii"),
        "audio_mime_type": "audio/wav",
    }

def _answer_question(body: AskRequest) -> AskResponse:
    if not settings.demo_employee_id or settings.demo_employee_id != "E102":
        raise HTTPException(status_code=503, detail="Demo employee context is not configured")
    context = [turn.model_dump() for turn in body.context]
    result = _graph().invoke({"question": body.question, "context": context})
    return AskResponse(
        answer=redact_pii(str(result.get("answer", ""))),
        citations=result.get("citations", []),
        route=str(result.get("route", "unknown")),
        refusal=bool(result.get("refusal", False)),
        tools=result.get("tools", []),
        generation_error=result.get("generation_error"),
        generation_path=result.get("generation_path"),
        generation_detail=result.get("generation_detail"),
    )


@app.post("/api/ask", response_model=AskResponse)
def ask(body: AskRequest):
    try:
        return _answer_question(body)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=503, detail="The helpdesk service is temporarily unavailable") from None


def _transcribe_and_speak(audio: bytes, media_type: str, question_filename: str, context: list[ConversationTurn] | None = None):
    """Run local STT, the same guarded LangGraph workflow, then local TTS on redacted text.

    A low-confidence transcript is returned as ``needs_confirmation`` with the
    recognized text preserved verbatim: the workflow and TTS are NOT run until
    the user explicitly confirms or retries.
    """
    from app.voice.local import (
        transcribe_audio,
        synthesize_wav,
        reset_transcription_confidence,
        last_transcription_confidence,
    )

    reset_transcription_confidence()
    transcript = transcribe_audio(audio)
    if not isinstance(transcript, str) or not transcript.strip() or len(transcript) > 2000:
        raise ValueError("Speech recognition returned an invalid transcript")
    confidence = last_transcription_confidence()
    if confidence is not None and confidence < CONFIRM_MIN_AVG_LOGPROB:
        logger.info(
            "transcript_needs_confirmation confidence=%.3f transcript=%r",
            confidence, transcript[:80],
        )
        return transcript, {"transcript": transcript, "needs_confirmation": True}, b""
    result = _answer_question(AskRequest(question=transcript, context=context or []))
    safe_answer = redact_pii(result.answer)
    speech = synthesize_wav(safe_answer)
    return transcript, result, speech


_VOICE_PIPELINE_LOCK = threading.Lock()

def _serialized_voice_pipeline(audio: bytes, media_type: str, question_filename: str, context: list[ConversationTurn]):
    with _VOICE_PIPELINE_LOCK:
        return _transcribe_and_speak(audio, media_type, question_filename, context)


@app.post("/api/voice")
async def voice(file: UploadFile = File(...), context_json: str = Form("[]")):
    media_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    try:
        parsed_context = json.loads(context_json)
        if not isinstance(parsed_context, list) or len(parsed_context) > 6:
            raise ValueError("Conversation context must contain at most six turns")
        context = [ConversationTurn.model_validate(turn) for turn in parsed_context]
        if sum(len(turn.content) for turn in context) > 3000:
            raise ValueError("Conversation context is too long")
    except (json.JSONDecodeError, TypeError, ValueError):
        await file.close()
        raise HTTPException(status_code=422, detail="Voice conversation context is invalid; start a new session") from None
    if media_type not in ALLOWED_AUDIO_TYPES:
        await file.close()
        raise HTTPException(status_code=415, detail="Unsupported audio format")
    chunks: list[bytes] = []
    size = 0
    try:
        while chunk := await file.read(64 * 1024):
            size += len(chunk)
            if size > MAX_AUDIO_BYTES:
                raise HTTPException(status_code=413, detail="Audio file exceeds the 20 MiB limit")
            chunks.append(chunk)
        if not size:
            raise HTTPException(status_code=400, detail="Audio file is empty")
        suffix = {"audio/wav": ".wav", "audio/x-wav": ".wav", "audio/mpeg": ".mp3", "audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".mp4"}[media_type]
        transcript, result, audio_bytes = await run_in_threadpool(
            _serialized_voice_pipeline, b"".join(chunks), media_type, "question" + suffix, context,
        )
        if isinstance(result, dict) and result.get("needs_confirmation"):
            # Ambiguous transcript: hand it back exactly as recognized, with no
            # workflow run and no speech. The UI asks the user to confirm/retry.
            return JSONResponse({
                "answer": "",
                "citations": [],
                "route": "confirmation",
                "refusal": False,
                "tools": [],
                "generation_error": None,
                "generation_path": None,
                "transcript": redact_pii(transcript),
                "needs_confirmation": True,
                "audio_base64": "",
                "audio_mime_type": "audio/wav",
            })
        return JSONResponse({
            **result.model_dump(),
            "answer": redact_pii(result.answer),
            "transcript": redact_pii(transcript),
            "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
            "audio_mime_type": "audio/wav",
        })
    except HTTPException:
        raise
    except ValueError as exc:
        message = str(exc)
        lower = message.lower()
        if "duration limit" in lower:
            detail = message
        elif "too short" in lower:
            detail = "Audio was too short to capture speech. Please speak again."
        elif "silent" in lower or "no audio stream" in lower or "no decodable samples" in lower:
            detail = "No speech was detected in that audio. Please try again."
        elif "empty" in lower or "unintelligible" in lower:
            detail = "I could not understand that. Please try again."
        elif "decoded" in lower or "non-finite" in lower:
            detail = "Audio format could not be decoded. Please try speaking again."
        else:
            detail = "Audio could not be transcribed as a valid question"
        raise HTTPException(status_code=422, detail=detail) from None
    except RuntimeError as exc:
        message = str(exc).lower()
        if "recognition" in message or "transcription" in message:
            detail = "Local speech recognition is unavailable. Check the speech model, codec support, and available RAM/VRAM."
        elif "synthesis" in message or "tts" in message:
            detail = "Local speech synthesis is unavailable. The text answer may still be available via text chat."
        else:
            detail = "Local voice processing is unavailable. Use text chat or check speech model/runtime resources."
        raise HTTPException(status_code=503, detail=detail) from None
    except Exception:
        raise HTTPException(status_code=502, detail="Local speech processing failed; check installed models and runtime resources") from None
    finally:
        await file.close()

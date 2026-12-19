"""Public HTTP boundary. Employee identity is backend configuration for this demo only."""
from __future__ import annotations
import base64
import hmac
import time
from collections import defaultdict, deque
from functools import lru_cache
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from app.config import settings
from app.agent.workflow import build_graph
from app.mcp.client import call_tool
from app.guardrails.policy import redact_pii

MAX_AUDIO_BYTES = 20 * 1024 * 1024
ALLOWED_AUDIO_TYPES = {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/webm", "audio/mp4"}

app = FastAPI(title="CONNOR Helpdesk API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
    allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Authorization"],
)

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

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

@lru_cache(maxsize=1)
def _graph():
    return build_graph(mcp_call=call_tool)

_request_times: dict[str, deque[float]] = defaultdict(deque)

@app.middleware("http")
async def protect_demo_endpoints(request: Request, call_next):
    if request.method == "POST" and request.url.path in {"/api/ask", "/api/voice"}:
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
        return {"status": "ready"}
    except Exception:
        raise HTTPException(status_code=503, detail="Required helpdesk dependencies are not ready") from None

# Backward-compatible liveness alias.
@app.get("/health")
def health():
    return liveness()

def _answer_question(body: AskRequest) -> AskResponse:
    if not settings.demo_employee_id or settings.demo_employee_id != "E102":
        raise HTTPException(status_code=503, detail="Demo employee context is not configured")
    result = _graph().invoke({"question": body.question})
    return AskResponse(
        answer=redact_pii(str(result.get("answer", ""))),
        citations=result.get("citations", []),
        route=str(result.get("route", "unknown")),
        refusal=bool(result.get("refusal", False)),
        tools=result.get("tools", []),
    )


@app.post("/api/ask", response_model=AskResponse)
def ask(body: AskRequest):
    try:
        return _answer_question(body)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=503, detail="The helpdesk service is temporarily unavailable") from None


def _transcribe_and_speak(audio: bytes, media_type: str, question_filename: str):
    """Run local STT, the same guarded LangGraph workflow, then local TTS on redacted text."""
    from app.voice.local import transcribe_audio, synthesize_wav

    transcript = transcribe_audio(audio)
    if not isinstance(transcript, str) or not transcript.strip() or len(transcript) > 2000:
        raise ValueError("Speech recognition returned an invalid transcript")
    result = _answer_question(AskRequest(question=transcript))
    safe_answer = redact_pii(result.answer)
    speech = synthesize_wav(safe_answer)
    return transcript, result, speech


@app.post("/api/voice")
async def voice(file: UploadFile = File(...)):
    media_type = (file.content_type or "").split(";", 1)[0].strip().lower()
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
        suffix = {"audio/wav": ".wav", "audio/x-wav": ".wav", "audio/mpeg": ".mp3", "audio/webm": ".webm", "audio/mp4": ".mp4"}[media_type]
        transcript, result, audio_bytes = await run_in_threadpool(
            _transcribe_and_speak, b"".join(chunks), media_type, "question" + suffix,
        )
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
        if "duration limit" in message or "too short" in message or "silent" in message:
            raise HTTPException(status_code=422, detail=message) from None
        raise HTTPException(status_code=422, detail="Audio could not be transcribed as a valid question") from None
    except Exception:
        raise HTTPException(status_code=502, detail="Local speech processing failed; check installed models and runtime resources") from None
    finally:
        await file.close()

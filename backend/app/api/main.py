from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from app.config import settings
from app.agent.workflow import build_graph
from app.mcp.client import call_tool
from app.guardrails.policy import redact_pii

app=FastAPI(title="CONNOR Helpdesk API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=[x.strip() for x in settings.cors_origins.split(",")], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

@app.get("/health")
def health(): return {"status":"ok"}

@app.post("/api/ask")
def ask(body: AskRequest, x_demo_employee: str | None = Header(default=None)):
    # The development environment is fixed to DEMO_EMPLOYEE_ID; client identity headers are ignored.
    # Replace this demo boundary with real authentication and server-verified claims before deployment.
    try: result=build_graph(mcp_call=call_tool).invoke({"question":body.question})
    except Exception as exc:
        raise HTTPException(503, "The helpdesk service is temporarily unavailable") from exc
    return {"answer":result.get("answer",""),"citations":result.get("citations",[]),"route":result.get("route"),"refusal":result.get("refusal",False),"tools":result.get("tools",[])}

@app.post("/api/voice")
async def voice(file: UploadFile = File(...), x_demo_employee: str | None = Header(default=None)):
    if not settings.openai_api_key: raise HTTPException(503,"Voice services require OPENAI_API_KEY")
    media_type=(file.content_type or "").split(";",1)[0].strip().lower()
    if media_type not in {"audio/wav","audio/mpeg","audio/webm","audio/mp4","audio/x-wav"}: raise HTTPException(415,"Unsupported audio format")
    from openai import OpenAI
    client=OpenAI(api_key=settings.openai_api_key)
    raw=await file.read()
    if len(raw)>20*1024*1024: raise HTTPException(413,"Audio file too large")
    import io, base64
    transcript=client.audio.transcriptions.create(model="whisper-1",file=(file.filename or "question.webm",io.BytesIO(raw),media_type)).text
    from starlette.concurrency import run_in_threadpool
    result=await run_in_threadpool(ask,AskRequest(question=transcript),x_demo_employee)
    spoken=client.audio.speech.create(model="tts-1",voice="alloy",input=redact_pii(result["answer"]),response_format="mp3")
    from fastapi.responses import JSONResponse
    return JSONResponse({**result,"transcript":redact_pii(transcript),"audio_base64":base64.b64encode(spoken.content).decode()})

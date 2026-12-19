"""Gradio is a thin client: all policy decisions and tools remain in the shared FastAPI agent."""
from __future__ import annotations
import atexit, base64, os, tempfile, uuid
from pathlib import Path
import gradio as gr
import requests

# In Colab, require the backend URL in notebook Secrets rather than silently
# sending reviewer requests to the notebook VM's localhost.
try:
    from google.colab import userdata
except ImportError:
    userdata = None
if userdata is not None:
    api_url = os.getenv("CONNOR_API_URL") or userdata.get("CONNOR_API_URL")
    if not api_url:
        raise RuntimeError("Set CONNOR_API_URL in Colab Secrets to the FastAPI service's HTTPS origin")
    os.environ["CONNOR_API_URL"] = api_url
    try:
        os.environ["CONNOR_DEMO_TOKEN"] = userdata.get("CONNOR_DEMO_TOKEN") or ""
    except Exception:
        os.environ.setdefault("CONNOR_DEMO_TOKEN", "")
API = os.getenv("CONNOR_API_URL", "http://localhost:8000").rstrip("/")
DEMO_TOKEN = os.getenv("CONNOR_DEMO_TOKEN", "").strip()
HEADERS = {"Authorization": f"Bearer {DEMO_TOKEN}"} if DEMO_TOKEN else {}
_audio_cache = tempfile.TemporaryDirectory(prefix="connor-gradio-audio-")
atexit.register(_audio_cache.cleanup)

def _decode_audio(encoded: str | None) -> str | None:
    if not encoded: return None
    payload = base64.b64decode(encoded, validate=True)
    destination = Path(_audio_cache.name) / f"answer-{uuid.uuid4().hex}.mp3"
    destination.write_bytes(payload)
    return str(destination)

def ask(text: str | None, audio_path: str | None):
    try:
        if audio_path:
            with open(audio_path, "rb") as audio_file:
                response = requests.post(f"{API}/api/voice", headers=HEADERS, files={"file": ("question.wav", audio_file, "audio/wav")}, timeout=(5, 90))
        else:
            if not text or not text.strip(): return "", "Enter a question or record one.", None, ""
            response = requests.post(f"{API}/api/ask", headers=HEADERS, json={"question": text}, timeout=(5, 90))
        if not response.ok:
            try: message = response.json().get("detail", "Request failed")
            except (ValueError, AttributeError): message = "Request failed"
            return text or "", str(message), None, ""
        result = response.json()
        if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
            return text or "", "The backend returned an invalid response.", None, ""
        transcript = result.get("transcript", text or "")
        audio_out = _decode_audio(result.get("audio_base64"))
        details = f"route={result.get('route')} · citations={result.get('citations', [])} · tools={result.get('tools', [])}"
        return transcript, result["answer"], audio_out, details
    except requests.RequestException:
        return text or "", "Could not reach the CONNOR backend. Check CONNOR_API_URL and network access.", None, ""
    except (ValueError, OSError):
        return text or "", "The backend returned invalid voice audio.", None, ""

with gr.Blocks(title="CONNOR Helpdesk") as demo:
    gr.Markdown("# CONNOR · Your intelligent workplace companion\nThis interface calls the same FastAPI graph, database, MCP server, and guardrails as the web client.")
    audio = gr.Audio(sources=["microphone"], type="filepath", label="Ask by voice")
    question = gr.Textbox(label="Or ask by text", placeholder="How do I request annual leave?")
    submit = gr.Button("Ask Connor")
    transcript = gr.Textbox(label="Transcription")
    answer = gr.Markdown(label="Answer")
    speech = gr.Audio(label="Spoken answer")
    details = gr.Textbox(label="Execution details")
    submit.click(ask, [question, audio], [transcript, answer, speech, details])
    gr.Examples(
        ["How do I request annual leave?", "How many leave days does E102 have left?", "What should I do if my laptop is lost?"],
        inputs=question,
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=True)

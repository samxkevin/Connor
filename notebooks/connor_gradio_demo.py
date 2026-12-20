"""Optional secondary Gradio UI; remote use requires a verified authenticated proxy."""
from __future__ import annotations

import atexit
import base64
import os
import tempfile
import uuid
from pathlib import Path

import gradio as gr
import requests

API_PORT = int(os.environ.get("API_PORT", "8000"))
if not 1 <= API_PORT <= 65535:
    raise ValueError("API_PORT must be between 1 and 65535")
API = f"http://127.0.0.1:{API_PORT}"
DEMO_TOKEN = ""
HEADERS = {"Authorization": f"Bearer {DEMO_TOKEN}"} if DEMO_TOKEN else {}
MIME_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
}
_audio_cache = tempfile.TemporaryDirectory(prefix="connor-local-audio-")
atexit.register(_audio_cache.cleanup)


def _decode_audio(encoded: str | None) -> str | None:
    if not encoded:
        return None
    payload = base64.b64decode(encoded, validate=True)
    destination = Path(_audio_cache.name) / f"answer-{uuid.uuid4().hex}.wav"
    destination.write_bytes(payload)
    return str(destination)


def ask(text: str | None, audio_path: str | None):
    try:
        if audio_path:
            path = Path(audio_path)
            mime = MIME_TYPES.get(path.suffix.lower())
            if mime is None:
                return "", "The microphone returned an unsupported audio format.", None, ""
            with path.open("rb") as audio_file:
                response = requests.post(
                    f"{API}/api/voice",
                    headers=HEADERS,
                    files={"file": (path.name, audio_file, mime)},
                    timeout=(5, 240),
                )
        else:
            if not text or not text.strip():
                return "", "Enter a question or record one.", None, ""
            response = requests.post(
                f"{API}/api/ask",
                headers=HEADERS,
                json={"question": text},
                timeout=(5, 240),
            )
        if not response.ok:
            try:
                message = response.json().get("detail", "Request failed")
            except (ValueError, AttributeError):
                message = "Request failed"
            return text or "", str(message), None, ""
        result = response.json()
        if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
            return text or "", "The local service returned an invalid response.", None, ""
        transcript = result.get("transcript", text or "")
        audio_out = _decode_audio(result.get("audio_base64"))
        citations = result.get("citations", [])
        ticket = next((part for part in result["answer"].split() if part.startswith("CON-")), "")
        details = (
            f"route={result.get('route')} | refusal={result.get('refusal')} | "
            f"tools={result.get('tools', [])} | ticket={ticket or 'none'} | citations={citations}"
        )
        return transcript, result["answer"], audio_out, details
    except requests.RequestException:
        return text or "", "Could not reach the local FastAPI process. Re-run the notebook startup section.", None, ""
    except (ValueError, OSError):
        return text or "", "The local service returned invalid voice audio.", None, ""


with gr.Blocks(title="CONNOR Helpdesk") as demo:
    gr.Markdown(
        "# CONNOR · Local HR/IT helpdesk demonstration\n"
        "Text and microphone questions use the same guarded LangGraph workflow, local policy index, "
        "independent MCP process and PostgreSQL database."
    )
    with gr.Row():
        question = gr.Textbox(label="Ask by text", placeholder="How do I request annual leave?")
        audio = gr.Audio(sources=["microphone"], type="filepath", label="Ask by microphone")
    submit = gr.Button("Ask CONNOR")
    transcript = gr.Textbox(label="Recognized question")
    answer = gr.Markdown(label="Guarded answer")
    speech = gr.Audio(label="Local spoken answer", type="filepath")
    details = gr.Textbox(label="Route, citations, tools and generated identifiers")
    submit.click(ask, [question, audio], [transcript, answer, speech, details])
    gr.Examples(
        [
            "How do I request annual leave?",
            "How many leave days does E102 have left?",
            "Create a helpdesk ticket for my demo laptop keyboard issue.",
        ],
        inputs=question,
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)

"""Notebook-embedded Gradio client for the existing local CONNOR API.

All helpdesk logic stays behind FastAPI. Gradio callbacks run in the kernel
process and send requests only to the configured loopback API address.
"""
from __future__ import annotations

import atexit
import base64
import os
from pathlib import Path
import tempfile
import threading
from typing import Any
from urllib.parse import urlsplit
import wave
import io

import requests

MAX_AUDIO_BYTES = 20 * 1024 * 1024
MIME_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
    ".m4a": "audio/mp4",
}
_ACTIVE_UI: "ConnorGradioUI | None" = None
_LAUNCH_LOCK = threading.RLock()


def local_api_url(port: int | str | None = None) -> str:
    raw = os.environ.get("API_PORT", "8000") if port is None else str(port)
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("API_PORT must be an integer between 1 and 65535") from exc
    if not 1 <= value <= 65535:
        raise ValueError("API_PORT must be between 1 and 65535")
    return f"http://127.0.0.1:{value}"


def _validate_api_url(url: str) -> str:
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
            or parsed.port is None or not 1 <= parsed.port <= 65535
            or parsed.username or parsed.password or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment):
        raise ValueError("CONNOR Gradio UI only accepts a loopback FastAPI URL with a valid port.")
    return f"http://127.0.0.1:{parsed.port}"


def _citation_payload(result: dict[str, Any]) -> dict[str, Any]:
    citations = result.get("citations", [])
    if not isinstance(citations, list):
        citations = []
    return {
        "citations": [item for item in citations if isinstance(item, dict)],
        "route": result.get("route", "unknown"),
        "refusal": result.get("refusal", False),
        "tools": result.get("tools", []) if isinstance(result.get("tools", []), list) else [],
    }


class ConnorGradioUI:
    """Build Blocks and callbacks that call the existing ask and voice APIs."""

    def __init__(self, api_url: str | None = None, *, session: Any = requests,
                 gradio_module: Any | None = None, audio_directory: str | Path | None = None):
        self.api_url = _validate_api_url(api_url or local_api_url())
        self.session = session
        if gradio_module is None:
            import gradio as gradio_module
        self.gr = gradio_module
        self._audio_temp = tempfile.TemporaryDirectory(prefix="connor-gradio-audio-", dir=audio_directory)
        self._audio_path: Path | None = None
        self.blocks = self._build()

    def _build(self):
        gr = self.gr
        with gr.Blocks(title="CONNOR Helpdesk") as demo:
            gr.Markdown(
                "# CONNOR · Local helpdesk demo\n"
                "Text and uploaded human-recorded audio use the existing guarded local API."
            )
            with gr.Tab("Text question"):
                question = gr.Textbox(label="Question", lines=3,
                                      placeholder="How do I request annual leave?")
                text_submit = gr.Button("Submit question", variant="primary")
                text_status = gr.Textbox(label="Status", interactive=False)
                text_answer = gr.Markdown(label="Answer")
                text_details = gr.JSON(label="Citations, route, refusal and MCP tools")
                text_submit.click(
                    self.submit_text,
                    inputs=[question],
                    outputs=[text_status, text_answer, text_details],
                )
            with gr.Tab("Upload recorded audio"):
                gr.Markdown("Upload one human-recorded audio file. This interface does not record from a microphone.")
                audio_file = gr.File(
                    label="Audio file",
                    file_types=[".wav", ".mp3", ".webm", ".mp4", ".m4a"],
                    type="filepath",
                )
                audio_submit = gr.Button("Submit audio", variant="primary")
                audio_status = gr.Textbox(label="Status", interactive=False)
                transcript = gr.Textbox(label="Transcript", lines=2, interactive=False)
                audio_answer = gr.Markdown(label="Answer")
                audio_details = gr.JSON(label="Citations, route, refusal and MCP tools")
                speech = gr.Audio(label="Generated speech", type="filepath")
                audio_submit.click(
                    self.submit_audio,
                    inputs=[audio_file],
                    outputs=[audio_status, transcript, audio_answer, audio_details, speech],
                )
        return demo

    def _post(self, endpoint: str, **kwargs):
        token = os.environ.get("DEMO_ACCESS_TOKEN", "")
        headers = {"Authorization": f"Bearer {token}"} if token else None
        if headers:
            kwargs["headers"] = headers
        return self.session.post(f"{self.api_url}{endpoint}", timeout=(5, 300), **kwargs)

    @staticmethod
    def _error(response: Any) -> str:
        message = "Request failed"
        try:
            body = response.json()
            if isinstance(body, dict) and isinstance(body.get("detail"), str):
                message = body["detail"][:500]
        except (ValueError, AttributeError):
            pass
        return f"API returned HTTP {getattr(response, 'status_code', 'error')}: {message}"

    def submit_text(self, question: str | None):
        if not isinstance(question, str) or not question.strip():
            return "Enter a question before submitting.", "", {}
        try:
            response = self._post("/api/ask", json={"question": question.strip()})
            if not response.ok:
                return self._error(response), "", {}
            result = response.json()
            if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
                return "The local API returned an invalid answer payload.", "", {}
            return "Request completed through the guarded local API.", result["answer"], _citation_payload(result)
        except requests.RequestException:
            return "Could not reach the local FastAPI service. Check startup and API_PORT.", "", {}
        except (ValueError, TypeError):
            return "The local API returned invalid JSON or an invalid response.", "", {}

    @staticmethod
    def _file_path(upload: Any) -> Path | None:
        if upload is None:
            return None
        raw_path = getattr(upload, "path", upload)
        if not isinstance(raw_path, (str, os.PathLike)):
            return None
        return Path(raw_path)

    def _clear_audio(self) -> None:
        if self._audio_path is not None:
            self._audio_path.unlink(missing_ok=True)
            self._audio_path = None

    def submit_audio(self, upload: Any):
        self._clear_audio()
        path = self._file_path(upload)
        if path is None:
            return "Choose an audio file first.", "", "", {}, None
        mime = MIME_TYPES.get(path.suffix.lower())
        if mime is None:
            return "Unsupported audio file. Upload WAV, MP3, WebM, MP4, or M4A.", "", "", {}, None
        try:
            if not path.is_file():
                return "The selected upload is not an accessible file.", "", "", {}, None
            size = path.stat().st_size
            if size <= 0:
                return "The selected audio file is empty.", "", "", {}, None
            if size > MAX_AUDIO_BYTES:
                return "Audio upload exceeds the 20 MiB limit.", "", "", {}, None
            with path.open("rb") as stream:
                response = self._post(
                    "/api/voice",
                    files={"file": (path.name, stream, mime)},
                )
            if not response.ok:
                return self._error(response), "", "", {}, None
            result = response.json()
            if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
                return "The local API returned an invalid answer payload.", "", "", {}, None
            transcript = result.get("transcript", "")
            encoded = result.get("audio_base64")
            if not isinstance(transcript, str) or not isinstance(encoded, str) or result.get("audio_mime_type") != "audio/wav":
                return "The voice API response is missing its transcript or WAV audio.", "", "", {}, None
            if len(encoded) > 4 * ((MAX_AUDIO_BYTES + 2) // 3):
                return "Generated speech exceeds the playback size limit.", "", "", {}, None
            try:
                audio_bytes = base64.b64decode(encoded, validate=True)
                with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
                    if wav.getnframes() <= 0:
                        raise ValueError("empty wav")
            except (ValueError, wave.Error, EOFError):
                return "The local API returned invalid WAV audio.", transcript, result["answer"], _citation_payload(result), None
            if len(audio_bytes) > MAX_AUDIO_BYTES:
                return "Generated speech exceeds the playback size limit.", "", "", {}, None
            self._clear_audio()
            self._audio_path = Path(self._audio_temp.name) / "response.wav"
            self._audio_path.write_bytes(audio_bytes)
            return (
                "Voice request completed through the guarded local API.",
                transcript,
                result["answer"],
                _citation_payload(result),
                str(self._audio_path),
            )
        except requests.RequestException:
            return "Could not reach the local FastAPI service. Check startup and API_PORT.", "", "", {}, None
        except OSError:
            return "Could not read the uploaded file or prepare generated audio.", "", "", {}, None
        except (ValueError, TypeError):
            return "The local API returned invalid JSON or an invalid response.", "", "", {}, None

    def launch(self):
        raw_port = os.environ.get("GRADIO_SERVER_PORT", "").strip()
        if raw_port:
            try:
                port = int(raw_port)
            except ValueError as exc:
                raise ValueError("GRADIO_SERVER_PORT must be an integer between 1 and 65535") from exc
            if not 1 <= port <= 65535:
                raise ValueError("GRADIO_SERVER_PORT must be between 1 and 65535")
        else:
            # Let Gradio scan its available port range; 7860 may remain occupied
            # by a prior kernel launch or another notebook process.
            port = None
        # Launch arguments verified against the pinned Gradio 5.50.0 API; loopback-bound; public sharing enabled by request.
        return self.blocks.launch(
            inline=True,
            share=True,
            server_name="127.0.0.1",
            server_port=port,
            prevent_thread_lock=True,
            show_error=True,
            debug=True,
            quiet=False,
        )

    def close(self) -> None:
        self._clear_audio()
        try:
            self.blocks.close()
        except (AttributeError, OSError):
            pass
        self._audio_temp.cleanup()


def close_notebook_ui() -> None:
    global _ACTIVE_UI
    with _LAUNCH_LOCK:
        if _ACTIVE_UI is not None:
            _ACTIVE_UI.close()
            _ACTIVE_UI = None


def launch_notebook_ui(api_url: str | None = None, **kwargs: Any):
    """Replace the prior notebook server, then launch an inline UI with a temporary share URL."""
    global _ACTIVE_UI
    with _LAUNCH_LOCK:
        close_notebook_ui()
        ui = ConnorGradioUI(api_url=api_url, **kwargs)
        try:
            ui.launch()
        except Exception:
            ui.close()
            raise
        _ACTIVE_UI = ui
        return ui.blocks


atexit.register(close_notebook_ui)

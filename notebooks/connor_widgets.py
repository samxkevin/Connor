"""Notebook-native controls for the local CONNOR API.

The browser communicates with the Python kernel through ipywidgets. The kernel,
not the browser, sends requests to the loopback-only FastAPI service.
"""
from __future__ import annotations

import base64
import html
import json
import os
from typing import Any
from urllib.parse import urlsplit

import requests

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_ALLOWED_MIME_TYPES = {
    "audio/wav", "audio/x-wav", "audio/mpeg", "audio/webm", "audio/mp4",
}
_EXTENSION_MIME_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
    ".m4a": "audio/mp4",
}


def local_api_url(port: int | str | None = None) -> str:
    """Return a validated loopback URL using the configured notebook API port."""
    raw_port = os.environ.get("API_PORT", "8000") if port is None else str(port)
    try:
        parsed_port = int(raw_port)
    except (TypeError, ValueError) as exc:
        raise ValueError("API_PORT must be an integer between 1 and 65535") from exc
    if not 1 <= parsed_port <= 65535:
        raise ValueError("API_PORT must be between 1 and 65535")
    return f"http://127.0.0.1:{parsed_port}"


def _validate_api_url(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("The notebook UI only supports the local loopback FastAPI address.")
    if parsed.port is None or not 1 <= parsed.port <= 65535:
        raise ValueError("The local API URL must include a valid port.")
    return f"http://127.0.0.1:{parsed.port}"


def _as_bytes(content: Any) -> bytes:
    if isinstance(content, bytes):
        return content
    if isinstance(content, bytearray):
        return bytes(content)
    if isinstance(content, memoryview):
        return content.tobytes()
    if hasattr(content, "tobytes"):
        result = content.tobytes()
        if isinstance(result, bytes):
            return result
    raise ValueError("The selected upload does not contain readable file bytes")


def parse_file_upload(value: Any) -> tuple[str, str, bytes]:
    """Normalize ipywidgets 7 mapping and ipywidgets 8 tuple upload values."""
    if not value:
        raise ValueError("Choose a non-empty audio file before submitting.")

    if isinstance(value, dict):
        entries = []
        for key, item in value.items():
            if not isinstance(item, dict):
                raise ValueError("The uploaded file metadata is malformed.")
            metadata = item.get("metadata")
            if isinstance(metadata, dict):
                meta = {**item, **metadata}
            else:
                meta = item
            entries.append((str(meta.get("name") or key), meta))
    elif isinstance(value, (tuple, list)):
        entries = []
        for item in value:
            if not isinstance(item, dict):
                raise ValueError("The uploaded file metadata is malformed.")
            entries.append((str(item.get("name") or ""), item))
    else:
        raise ValueError("The widget returned an unsupported upload representation.")

    if len(entries) != 1:
        raise ValueError("Upload exactly one audio file at a time.")

    filename, metadata = entries[0]
    if not filename or not isinstance(metadata, dict):
        raise ValueError("The uploaded file is missing its filename or metadata.")
    content = _as_bytes(metadata.get("content"))
    if not content:
        raise ValueError("The selected audio file is empty.")

    declared_size = metadata.get("size")
    if declared_size is not None:
        try:
            parsed_size = int(declared_size)
        except (TypeError, ValueError) as exc:
            raise ValueError("The uploaded file size metadata is malformed.") from exc
        if parsed_size < 0:
            raise ValueError("The uploaded file size metadata is malformed.")
        if parsed_size > MAX_UPLOAD_BYTES:
            raise ValueError("Audio upload exceeds the 20 MiB limit.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Audio upload exceeds the 20 MiB limit.")

    extension_mime = _EXTENSION_MIME_TYPES.get(os.path.splitext(filename)[1].lower())
    supplied_mime = str(metadata.get("type") or metadata.get("content_type") or "").split(";", 1)[0].strip().lower()
    mime_type = extension_mime or (supplied_mime if supplied_mime in _ALLOWED_MIME_TYPES else None)
    if mime_type not in _ALLOWED_MIME_TYPES:
        raise ValueError("Unsupported audio file. Upload WAV, MP3, WebM, MP4, or M4A audio.")
    return filename, mime_type, content


class ConnorNotebookUI:
    """Build widgets and submit requests to the existing local FastAPI endpoints."""

    def __init__(
        self,
        api_url: str | None = None,
        *,
        session: Any = requests,
        widgets_module: Any | None = None,
        display_fn: Any | None = None,
        audio_factory: Any | None = None,
    ):
        if widgets_module is None:
            import ipywidgets as widgets_module
        if display_fn is None or audio_factory is None:
            from IPython.display import Audio, display
            display_fn = display_fn or display
            audio_factory = audio_factory or Audio
        self.api_url = _validate_api_url(api_url or local_api_url())
        self.session = session
        self.display = display_fn
        self.audio_factory = audio_factory
        self._build_widgets(widgets_module)

    def _build_widgets(self, widgets: Any) -> None:
        self.question = widgets.Textarea(
            description="Question:", placeholder="How do I request annual leave?", rows=2,
            layout=widgets.Layout(width="100%"),
        )
        self.text_submit = widgets.Button(description="Submit text", button_style="primary")
        self.file_upload = widgets.FileUpload(
            accept=".wav,.mp3,.webm,.mp4,.m4a,audio/wav,audio/mpeg,audio/webm,audio/mp4",
            multiple=False,
            description="Choose recorded audio",
        )
        self.audio_submit = widgets.Button(description="Submit uploaded audio", button_style="primary")
        self.status = widgets.HTML()
        self.transcript = widgets.Textarea(description="Transcript:", rows=2, disabled=True, layout=widgets.Layout(width="100%"))
        self.answer = widgets.HTML()
        self.details = widgets.HTML()
        self.playback = widgets.Output()
        self.text_submit.on_click(self._submit_text)
        self.audio_submit.on_click(self._submit_audio)
        self.widget = widgets.VBox([
            widgets.HTML("<h3>CONNOR · Notebook-native helpdesk</h3><p>Text or upload one human-recorded WAV, MP3, WebM, MP4, or M4A file. Audio is sent from this kernel to the local API; no microphone capture or public link is used.</p>"),
            self.question,
            self.text_submit,
            self.file_upload,
            self.audio_submit,
            self.status,
            self.transcript,
            self.answer,
            self.details,
            self.playback,
        ], layout=widgets.Layout(width="100%"))

    def _set_status(self, message: str, *, error: bool = False) -> None:
        color = "#b42318" if error else "#175cd3"
        self.status.value = f'<div role="status" style="color:{color}">{html.escape(message)}</div>'

    def _clear_result(self) -> None:
        self.transcript.value = ""
        self.answer.value = ""
        self.details.value = ""
        self.playback.clear_output(wait=True)

    def _submit_text(self, _button: Any) -> None:
        question = self.question.value.strip()
        if not question:
            self._set_status("Enter a question before submitting.", error=True)
            return
        self._clear_result()
        try:
            response = self.session.post(
                f"{self.api_url}/api/ask",
                json={"question": question},
                timeout=(5, 240),
            )
            self._handle_response(response, voice=False)
        except requests.RequestException:
            self._set_status("Could not reach the local FastAPI service. Check the notebook startup cells and API_PORT.", error=True)

    def _submit_audio(self, _button: Any) -> None:
        try:
            filename, mime_type, content = parse_file_upload(self.file_upload.value)
        except (TypeError, ValueError) as exc:
            self._set_status(str(exc), error=True)
            return
        self._clear_result()
        try:
            response = self.session.post(
                f"{self.api_url}/api/voice",
                files={"file": (filename, content, mime_type)},
                timeout=(5, 300),
            )
            self._handle_response(response, voice=True)
        except requests.RequestException:
            self._set_status("Could not reach the local FastAPI service. Check the notebook startup cells and API_PORT.", error=True)

    def _handle_response(self, response: Any, *, voice: bool) -> None:
        if not getattr(response, "ok", False):
            detail = "Request failed"
            try:
                body = response.json()
                if isinstance(body, dict) and isinstance(body.get("detail"), str):
                    detail = body["detail"][:500]
            except (ValueError, AttributeError):
                pass
            self._set_status(f"API returned HTTP {getattr(response, 'status_code', 'error')}: {detail}", error=True)
            return
        try:
            body = response.json()
        except (ValueError, AttributeError):
            self._set_status("The local API returned invalid JSON.", error=True)
            return
        if not isinstance(body, dict) or not isinstance(body.get("answer"), str):
            self._set_status("The local API returned an invalid answer payload.", error=True)
            return

        transcript = body.get("transcript", "") if voice else ""
        if not isinstance(transcript, str):
            transcript = ""
        self.transcript.value = transcript
        citations = body.get("citations", [])
        if not isinstance(citations, list):
            citations = []
        answer = html.escape(body["answer"])
        citation_html = ""
        if citations:
            rendered = []
            for citation in citations:
                if not isinstance(citation, dict):
                    continue
                title = html.escape(str(citation.get("title", "")))
                section = html.escape(str(citation.get("section", "")))
                source = html.escape(str(citation.get("source_path", "")))
                rendered.append(f"<li><strong>{title}</strong> — {section} <small>{source}</small></li>")
            if rendered:
                citation_html = "<h4>Citations</h4><ul>" + "".join(rendered) + "</ul>"
        self.answer.value = f"<div style='white-space:pre-wrap'>{answer}</div>{citation_html}"
        tools = body.get("tools", [])
        if not isinstance(tools, list):
            tools = []
        details = {
            "route": body.get("route", "unknown"),
            "refusal": body.get("refusal", "unknown"),
            "tools": tools,
        }
        self.details.value = "<pre>" + html.escape(json.dumps(details, ensure_ascii=False, indent=2)) + "</pre>"

        if voice:
            if body.get("audio_mime_type") != "audio/wav" or not isinstance(body.get("audio_base64"), str):
                self._set_status("The voice API response did not contain a supported WAV result.", error=True)
                return
            encoded = body["audio_base64"]
            if len(encoded) > 4 * ((MAX_UPLOAD_BYTES + 2) // 3):
                self._set_status("The returned audio exceeds the notebook playback limit.", error=True)
                return
            try:
                audio_bytes = base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError):
                self._set_status("The local API returned malformed audio data.", error=True)
                return
            if not audio_bytes or len(audio_bytes) > MAX_UPLOAD_BYTES:
                self._set_status("The local API returned empty or oversized audio.", error=True)
                return
            self.playback.clear_output(wait=True)
            with self.playback:
                self.display(self.audio_factory(data=audio_bytes, format="wav"))
        self._set_status("Request completed through the guarded local API.")


def create_notebook_ui(api_url: str | None = None, **kwargs: Any) -> ConnorNotebookUI:
    """Convenience constructor used by the notebook's final cell."""
    return ConnorNotebookUI(api_url=api_url, **kwargs)

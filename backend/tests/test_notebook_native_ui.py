import base64
import datetime as dt
from types import SimpleNamespace

import ipywidgets as widgets
import pytest
import requests
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.connor_widgets import (
    MAX_UPLOAD_BYTES,
    ConnorNotebookUI,
    local_api_url,
    parse_file_upload,
)


class FakeResponse:
    def __init__(self, body, status=200):
        self.body = body
        self.status_code = status
        self.ok = 200 <= status < 400

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response = response or FakeResponse({"answer": "Local answer", "citations": [], "route": "scope", "refusal": True, "tools": []})
        self.error = error
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.error:
            raise self.error
        return self.response


def make_ui(session):
    displayed = []
    played = []
    def audio_factory(data, format):
        played.append((data, format))
        return SimpleNamespace(data=data, format=format)
    ui = ConnorNotebookUI(
        session=session,
        widgets_module=widgets,
        display_fn=displayed.append,
        audio_factory=audio_factory,
    )
    return ui, displayed, played


def test_widget_construction_and_text_callback_posts_guarded_api_payload(monkeypatch):
    monkeypatch.setenv("API_PORT", "8124")
    session = FakeSession(FakeResponse({
        "answer": "Leave requests need manager approval.",
        "citations": [{"title": "Leave Policy", "section": "Requests", "source_path": "leave.md"}],
        "route": "rag", "refusal": False, "tools": [],
    }))
    ui, _displayed, _played = make_ui(session)
    assert isinstance(ui.widget, widgets.VBox)
    assert isinstance(ui.question, widgets.Textarea)
    assert isinstance(ui.text_submit, widgets.Button)
    assert isinstance(ui.file_upload, widgets.FileUpload)
    assert isinstance(ui.audio_submit, widgets.Button)
    ui.question.value = "How do I request leave?"
    ui.text_submit.click()
    url, request = session.calls[0]
    assert url == "http://127.0.0.1:8124/api/ask"
    assert request["json"] == {"question": "How do I request leave?"}
    assert "Leave Policy" in ui.answer.value and "leave.md" in ui.answer.value
    assert "&quot;route&quot;: &quot;rag&quot;" in ui.details.value
    assert "&quot;refusal&quot;: false" in ui.details.value
    assert ui.transcript.value == ""


def test_file_upload_parser_supports_ipywidgets_8_tuple_and_v7_mapping():
    data = b"recorded audio"
    v8_value = ({
        "name": "question.m4a", "type": "audio/mp4", "size": len(data),
        "last_modified": None, "content": memoryview(data),
    },)
    assert parse_file_upload(v8_value) == ("question.m4a", "audio/mp4", data)

    v7_value = {
        "question.wav": {
            "metadata": {"name": "question.wav", "type": "audio/x-wav", "size": len(data)},
            "content": memoryview(data),
        }
    }
    assert parse_file_upload(v7_value) == ("question.wav", "audio/wav", data)


def test_supported_audio_extensions_map_to_api_mime_types():
    data = b"audio"
    cases = {
        "q.wav": "audio/wav", "q.mp3": "audio/mpeg", "q.webm": "audio/webm",
        "q.mp4": "audio/mp4", "q.m4a": "audio/mp4",
    }
    for filename, expected_mime in cases.items():
        value = ({"name": filename, "type": "application/octet-stream", "size": len(data), "content": data},)
        assert parse_file_upload(value)[1] == expected_mime


def test_empty_malformed_and_oversized_uploads_are_rejected():
    with pytest.raises(ValueError, match="Choose"):
        parse_file_upload(())
    with pytest.raises(ValueError, match="empty"):
        parse_file_upload(({"name": "q.wav", "type": "audio/wav", "size": 0, "content": b""},))
    with pytest.raises(ValueError, match="metadata is malformed"):
        parse_file_upload(({"name": "q.wav", "type": "audio/wav", "size": "bad", "content": b"a"},))
    with pytest.raises(ValueError, match="20 MiB"):
        parse_file_upload(({"name": "q.wav", "type": "audio/wav", "size": MAX_UPLOAD_BYTES + 1, "content": b"a"},))
    with pytest.raises(ValueError, match="20 MiB"):
        parse_file_upload(({"name": "q.wav", "type": "audio/wav", "content": b"a" * (MAX_UPLOAD_BYTES + 1)},))
    with pytest.raises(ValueError, match="Unsupported audio"):
        parse_file_upload(({"name": "q.txt", "type": "text/plain", "size": 1, "content": b"x"},))
    with pytest.raises(ValueError, match="exactly one"):
        parse_file_upload((
            {"name": "a.wav", "type": "audio/wav", "size": 1, "content": b"a"},
            {"name": "b.wav", "type": "audio/wav", "size": 1, "content": b"b"},
        ))


def test_audio_submit_posts_bytes_to_voice_api_and_prepares_inline_wav_playback():
    audio_bytes = b"RIFF\x00\x00WAVE"
    body = {
        "answer": "Your request is recorded.",
        "transcript": "My laptop keyboard is broken.",
        "citations": [{"title": "IT Helpdesk", "section": "Tickets", "source_path": "it.md"}],
        "route": "ticket", "refusal": False, "tools": ["create_helpdesk_ticket"],
        "audio_base64": base64.b64encode(audio_bytes).decode("ascii"), "audio_mime_type": "audio/wav",
    }
    session = FakeSession(FakeResponse(body))
    ui, displayed, played = make_ui(session)
    recorded = b"human-recorded audio bytes"
    ui.file_upload.value = ({
        "name": "human-recording.webm", "type": "audio/webm", "size": len(recorded), "last_modified": dt.datetime.now(dt.timezone.utc), "content": memoryview(recorded),
    },)
    ui.audio_submit.click()
    url, request = session.calls[0]
    assert url == "http://127.0.0.1:8000/api/voice"
    assert request["files"] == {"file": ("human-recording.webm", recorded, "audio/webm")}
    assert ui.transcript.value == "My laptop keyboard is broken."
    assert "IT Helpdesk" in ui.answer.value and "ticket" in ui.details.value
    assert played == [(audio_bytes, "wav")]
    assert displayed and displayed[0].data == audio_bytes
    encoded_audio = base64.b64encode(audio_bytes).decode("ascii")
    for output in (ui.status, ui.transcript, ui.answer, ui.details):
        assert encoded_audio not in output.value
        assert "/tmp/" not in output.value


def test_non_success_malformed_audio_response_and_connection_failure_show_safe_errors():
    session = FakeSession(FakeResponse({"detail": "Unsupported audio format"}, status=415))
    ui, _displayed, played = make_ui(session)
    ui.file_upload.value = ({"name": "q.wav", "type": "audio/wav", "size": 1, "last_modified": dt.datetime.now(dt.timezone.utc), "content": b"a"},)
    ui.audio_submit.click()
    assert "HTTP 415" in ui.status.value
    assert not played

    malformed = FakeSession(FakeResponse({
        "answer": "Answer", "transcript": "question", "citations": [], "route": "rag", "refusal": False,
        "tools": [], "audio_base64": "%%%", "audio_mime_type": "audio/wav",
    }))
    ui, _displayed, played = make_ui(malformed)
    ui.file_upload.value = ({"name": "q.wav", "type": "audio/wav", "size": 1, "last_modified": dt.datetime.now(dt.timezone.utc), "content": b"a"},)
    ui.audio_submit.click()
    assert "malformed audio" in ui.status.value
    assert not played

    failed = FakeSession(error=requests.ConnectionError("private network detail"))
    ui, _displayed, _played = make_ui(failed)
    ui.question.value = "Tell me about leave"
    ui.text_submit.click()
    assert "Could not reach the local FastAPI service" in ui.status.value
    assert "private network detail" not in ui.status.value


def test_malformed_audio_file_is_posted_to_api_and_api_validation_is_shown():
    session = FakeSession(FakeResponse({"detail": "Audio could not be transcribed as a valid question"}, status=422))
    ui, _displayed, played = make_ui(session)
    malformed = b"not a real WAV container"
    ui.file_upload.value = ({
        "name": "bad.wav", "type": "audio/wav", "size": len(malformed),
        "last_modified": dt.datetime.now(dt.timezone.utc), "content": malformed,
    },)
    ui.audio_submit.click()
    assert session.calls[0][0].endswith("/api/voice")
    assert session.calls[0][1]["files"]["file"][1] == malformed
    assert "HTTP 422" in ui.status.value
    assert "valid question" in ui.status.value
    assert not played


def test_text_non_success_response_is_reported_without_claiming_success():
    session = FakeSession(FakeResponse({"detail": "Question is too long"}, status=422))
    ui, _displayed, _played = make_ui(session)
    ui.question.value = "A question"
    ui.text_submit.click()
    assert "HTTP 422" in ui.status.value
    assert "Question is too long" in ui.status.value
    assert ui.answer.value == ""


def test_empty_text_and_configured_port_validation(monkeypatch):
    monkeypatch.setenv("API_PORT", "8765")
    assert local_api_url() == "http://127.0.0.1:8765"
    assert local_api_url("8766") == "http://127.0.0.1:8766"
    with pytest.raises(ValueError, match="between 1 and 65535"):
        local_api_url("70000")
    with pytest.raises(ValueError, match="loopback"):
        ConnorNotebookUI("https://example.invalid", widgets_module=widgets, display_fn=lambda _: None, audio_factory=lambda **_: None)

    session = FakeSession()
    ui, _displayed, _played = make_ui(session)
    ui.question.value = "  "
    ui.text_submit.click()
    assert "Enter a question" in ui.status.value
    assert session.calls == []

import base64
import io
import sys
import wave
from pathlib import Path
import pytest
import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks import connor_gradio_demo as ui_module
from notebooks.connor_gradio_demo import ConnorGradioUI, local_api_url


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
        if "files" in kwargs:
            upload = kwargs["files"]["file"]
            kwargs["files"]["file"] = (upload[0], upload[1].read(), upload[2])
        self.calls.append((url, kwargs))
        if self.error:
            raise self.error
        return self.response


class Component:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.events = []
        FakeGradioRegistry.items.append(self)

    def click(self, fn, inputs, outputs):
        self.events.append((fn, inputs, outputs))


class Container(Component):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class FakeBlocks(Container):
    instances = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.closed = False
        self.launch_args = None
        type(self).instances.append(self)

    def launch(self, **kwargs):
        self.launch_args = kwargs
        return self, "http://127.0.0.1:7860", None

    def close(self):
        self.closed = True


class FakeGradio:
    Blocks = FakeBlocks
    Tab = Container
    Markdown = Component
    Textbox = Component
    Button = Component
    JSON = Component
    File = Component
    Audio = Component


@pytest.fixture(autouse=True)
def clear_active_ui():
    ui_module.close_notebook_ui()
    FakeBlocks.instances.clear()
    FakeGradioRegistry.items.clear()
    yield
    ui_module.close_notebook_ui()


def make_wav():
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 160)
    return output.getvalue()


def test_gradio_blocks_builds_separate_text_and_audio_tabs_with_inline_outputs():
    session = FakeSession()
    ui = ConnorGradioUI("http://127.0.0.1:8123", session=session, gradio_module=FakeGradio)
    assert isinstance(ui.blocks, FakeBlocks)
    assert ui.blocks.kwargs["title"] == "CONNOR Helpdesk"
    buttons = [item for item in _components(ui.blocks) if isinstance(item, Component) and item.events]
    assert len(buttons) == 2
    tabs = [item for item in _components(ui.blocks) if isinstance(item, Container) and item.args]
    assert [tab.args[0] for tab in tabs] == ["Text question", "Upload recorded audio"]
    assert buttons[0].events[0][0] == ui.submit_text
    assert buttons[1].events[0][0] == ui.submit_audio
    audio_inputs = [item for item in _components(ui.blocks) if item.kwargs.get("type") == "filepath"]
    assert any(item.kwargs.get("file_types") == [".wav", ".mp3", ".webm", ".mp4", ".m4a"] for item in audio_inputs)
    ui.close()


def _components(_root):
    # Components are captured as they are constructed by the fake module.
    return FakeGradioRegistry.items


class FakeGradioRegistry:
    items = []


def test_text_callback_posts_real_ask_contract_and_preserves_citations():
    session = FakeSession(FakeResponse({
        "answer": "Request leave through the portal.",
        "citations": [{"title": "Leave Policy", "section": "Requesting", "source_path": "leave.md"}],
        "route": "rag", "refusal": False, "tools": [],
    }))
    ui = ConnorGradioUI("http://127.0.0.1:8124", session=session, gradio_module=FakeGradio)
    status, answer, details = ui.submit_text("  How do I request leave? ")
    assert session.calls[0] == ("http://127.0.0.1:8124/api/ask", {"json": {"question": "How do I request leave?"}, "timeout": (5, 300)})
    assert "completed" in status and answer == "Request leave through the portal."
    assert details["citations"][0]["source_path"] == "leave.md"
    assert details["route"] == "rag" and details["refusal"] is False
    ui.close()


def test_audio_callback_uploads_file_to_voice_contract_and_returns_valid_wav(tmp_path):
    source = tmp_path / "sample.m4a"
    source.write_bytes(b"human-recorded audio")
    wav_bytes = make_wav()
    session = FakeSession(FakeResponse({
        "answer": "Ticket created.", "transcript": "My laptop is broken.",
        "citations": [{"title": "IT", "section": "Tickets", "source_path": "it.md"}],
        "route": "ticket", "refusal": False, "tools": ["create_helpdesk_ticket"],
        "audio_base64": base64.b64encode(wav_bytes).decode(), "audio_mime_type": "audio/wav",
    }))
    ui = ConnorGradioUI(session=session, gradio_module=FakeGradio)
    status, transcript, answer, details, speech_path = ui.submit_audio(str(source))
    url, kwargs = session.calls[0]
    assert url == "http://127.0.0.1:8000/api/voice"
    assert kwargs["files"]["file"] == ("sample.m4a", b"human-recorded audio", "audio/mp4")
    assert transcript == "My laptop is broken." and answer == "Ticket created."
    assert details["citations"][0]["source_path"] == "it.md"
    assert Path(speech_path).read_bytes() == wav_bytes
    assert "completed" in status
    ui.close()


def test_api_and_upload_errors_are_visible_and_safe(tmp_path):
    failed = ConnorGradioUI(session=FakeSession(FakeResponse({"detail": "Request rejected"}, 422)), gradio_module=FakeGradio)
    status, answer, _details = failed.submit_text("Question")
    assert "HTTP 422" in status and "Request rejected" in status and answer == ""
    failed.close()

    unavailable = ConnorGradioUI(session=FakeSession(error=requests.ConnectionError("secret")), gradio_module=FakeGradio)
    assert "Could not reach" in unavailable.submit_text("Question")[0]
    assert "secret" not in unavailable.submit_text("Question")[0]
    unavailable.close()

    voice_error = ConnorGradioUI(session=FakeSession(FakeResponse({"detail": "Audio rejected"}, 415)), gradio_module=FakeGradio)
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"audio")
    voice_status = voice_error.submit_audio(str(audio_path))[0]
    assert "HTTP 415" in voice_status and "Audio rejected" in voice_status
    voice_error.close()

    unsupported = ConnorGradioUI(gradio_module=FakeGradio)
    path = tmp_path / "audio.txt"
    path.write_text("no")
    assert "Unsupported audio" in unsupported.submit_audio(str(path))[0]
    assert "Choose an audio file" in unsupported.submit_audio(None)[0]
    unsupported.close()


def test_api_json_and_audio_payload_validation():
    bad_json = ConnorGradioUI(session=FakeSession(FakeResponse(ValueError("bad json"))), gradio_module=FakeGradio)
    assert "invalid JSON" in bad_json.submit_text("Question")[0]
    bad_json.close()

    path = Path("unused.wav")
    response = FakeResponse({
        "answer": "Answer", "transcript": "question", "citations": [], "route": "rag", "refusal": False,
        "tools": [], "audio_base64": "%%%", "audio_mime_type": "audio/wav",
    })
    ui = ConnorGradioUI(session=FakeSession(response), gradio_module=FakeGradio)
    # Use a small valid upload while faking an invalid response audio payload.
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        upload = Path(folder) / path
        upload.write_bytes(b"input audio")
        result = ui.submit_audio(str(upload))
    assert "invalid WAV" in result[0]
    ui.close()


def test_launch_is_loopback_shared_and_reexecution_closes_previous_server(monkeypatch):
    monkeypatch.delenv("GRADIO_SERVER_PORT", raising=False)
    first = ui_module.launch_notebook_ui(gradio_module=FakeGradio)
    first_blocks = FakeBlocks.instances[-1]
    assert isinstance(first, FakeBlocks)
    assert first_blocks.launch_args == {
        "inline": True, "share": True, "server_name": "127.0.0.1", "server_port": None,
        "prevent_thread_lock": True, "show_error": True, "debug": True, "quiet": False,
    }
    second = ui_module.launch_notebook_ui(gradio_module=FakeGradio)
    assert isinstance(second, FakeBlocks)
    assert first_blocks.closed
    assert len(FakeBlocks.instances) == 2


def test_loopback_api_url_validation(monkeypatch):
    monkeypatch.setenv("API_PORT", "8765")
    assert local_api_url() == "http://127.0.0.1:8765"
    with pytest.raises(ValueError, match="loopback"):
        ConnorGradioUI("https://example.invalid", gradio_module=FakeGradio)

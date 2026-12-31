import base64
import io
import os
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
            payload = upload[1].read() if hasattr(upload[1], "read") else upload[1]
            kwargs["files"]["file"] = (upload[0], payload, upload[2])
        self.calls.append((url, kwargs))
        if self.error:
            raise self.error
        return self.response


class FakeEvent:
    """Mimics Gradio's chainable event: click(...).then(...)"""

    def __init__(self, fn, inputs, outputs, kwargs):
        self.fn = fn
        self.inputs = inputs
        self.outputs = outputs
        self.kwargs = kwargs
        self.chained = []

    def then(self, fn, inputs=None, outputs=None, **kwargs):
        event = FakeEvent(fn, inputs, outputs, kwargs)
        self.chained.append(event)
        return event


class Component:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.events = []
        FakeGradioRegistry.items.append(self)

    def click(self, fn, inputs=None, outputs=None, **kwargs):
        event = FakeEvent(fn, inputs, outputs, kwargs)
        self.events.append(event)
        return event

    def submit(self, fn, inputs=None, outputs=None, **kwargs):
        event = FakeEvent(fn, inputs, outputs, kwargs)
        self.events.append(event)
        return event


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
    Tabs = Container
    Row = Container
    Column = Container
    Accordion = Container
    Markdown = Component
    HTML = Component
    Chatbot = Component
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


def test_gradio_hosted_mode_hides_optional_voice_controls(monkeypatch):
    monkeypatch.setenv("CONNOR_ENABLE_VOICE", "false")
    ui = ConnorGradioUI("http://127.0.0.1:8123", session=FakeSession(), gradio_module=FakeGradio)
    components = _components(ui.blocks)
    tabs = [item for item in components if isinstance(item, Container) and item.args]
    labels = [tab.args[0] for tab in tabs if tab.args and tab.args[0] in {"Text conversation", "Continuous voice", "Upload a recording"}]
    assert labels == ["Text conversation"]
    html_blocks = [item for item in components if isinstance(item, Component) and item.args and isinstance(item.args[0], str)]
    assert not any("connor-voice-start" in item.args[0] for item in html_blocks)
    assert not any(item.kwargs.get("elem_id") in {"connor-intro-play", "connor-intro-audio"} for item in components)
    ui.close()


def test_gradio_workspace_builds_conversation_voice_and_upload_modes():
    ui = ConnorGradioUI("http://127.0.0.1:8123", session=FakeSession(), gradio_module=FakeGradio)
    assert isinstance(ui.blocks, FakeBlocks)
    assert ui.blocks.kwargs["title"] == "CONNOR · HR & IT helpdesk"
    components = _components(ui.blocks)
    tabs = [item for item in components if isinstance(item, Container) and item.args]
    labels = [tab.args[0] for tab in tabs if tab.args[0] in {"Text conversation", "Continuous voice", "Upload a recording"}]
    assert labels == ["Text conversation", "Continuous voice", "Upload a recording"]
    chatbots = [item for item in components if isinstance(item, Component) and item.kwargs.get("height") == 520]
    assert chatbots and "messages" == chatbots[0].kwargs["type"]
    html_blocks = [item for item in components if isinstance(item, Component) and item.args and isinstance(item.args[0], str)]
    voice_markup = next(item.args[0] for item in html_blocks if "connor-voice-start" in item.args[0])
    assert "connor-voice-wave" in voice_markup and "connor-voice-end" in voice_markup
    files = [item for item in components if item.kwargs.get("type") == "filepath"]
    assert any(item.kwargs.get("file_types") == [".wav", ".mp3", ".webm", ".ogg", ".mp4", ".m4a"] for item in files)
    assert "--surface" in ui.blocks.kwargs["css"] and "localStorage" in ui.blocks.kwargs["js"]
    assert 'data-connor-theme="light"' in ui.blocks.kwargs["css"]
    assert 'data-connor-theme="dark"' in ui.blocks.kwargs["css"]
    assert "prefers-color-scheme: dark" in ui.blocks.kwargs["js"]
    assert "--bg: #141a16" in ui.blocks.kwargs["css"]
    assert "#050605" not in ui.blocks.kwargs["css"]
    assert "'Inter'" in ui.blocks.kwargs["css"] and "'IBM Plex Mono'" in ui.blocks.kwargs["css"]
    assert "#connor-atmosphere" in ui.blocks.kwargs["css"] and "--pointer-x" in ui.blocks.kwargs["css"]
    assert "bindAtmosphere();" not in ui.blocks.kwargs["js"]
    assert "font: 400 clamp" in ui.blocks.kwargs["css"] and "font: 800" not in ui.blocks.kwargs["css"]
    assert "footer" in ui.blocks.kwargs["css"]
    assert "--button-primary-background-fill:var(--accent)" in ui.blocks.kwargs["css"]
    assert "connor-intro-copy" in ui.blocks.kwargs["css"] and "connor-tagline" in ui.blocks.kwargs["css"]
    assert "connor-compose-row" in ui.blocks.kwargs["css"] and "min-height:60px" in ui.blocks.kwargs["css"]
    assert "--accent-2" in ui.blocks.kwargs["css"] and "#f97316" in ui.blocks.kwargs["css"].lower()
    assert "C.starting" in ui.blocks.kwargs["js"] and "fetchDeadline" in ui.blocks.kwargs["js"]
    assert "Microphone permission is taking too long" in ui.blocks.kwargs["js"]
    assert "min-width: 0" in ui.blocks.kwargs["css"] and "max-width" in ui.blocks.kwargs["css"]
    assert "/connor-voice/health" in ui.blocks.kwargs["js"]
    # Freeze regression: theme-button writes must be guarded and the pointer
    # gradient must live on a scoped glow layer (not documentElement).
    assert "b.textContent !== text" in ui.blocks.kwargs["js"]
    assert "connor-glow" in ui.blocks.kwargs["js"] and "connor-glow" in ui.blocks.kwargs["css"]
    assert "prefers-reduced-motion" in ui.blocks.kwargs["js"]
    assert "concurrency_id" not in str(ui.blocks.kwargs)  # wiring asserted below via events
    ui.close()


def _components(_root):
    # Components are captured as they are constructed by the fake module.
    return FakeGradioRegistry.items


class FakeGradioRegistry:
    items = []


def test_text_callback_posts_real_ask_contract_and_preserves_citations():
    session = FakeSession(FakeResponse({
        "answer": "Requests for annual leave should be submitted in the employee portal at least five working days in advance and are subject to manager approval.",
        "citations": [{"title": "Leave And Attendance", "section": "Annual leave", "source_path": "leave-and-attendance.md"}],
        "route": "rag", "refusal": False, "tools": [],
    }))
    ui = ConnorGradioUI("http://127.0.0.1:8124", session=session, gradio_module=FakeGradio)
    history, prompt, cards, details = ui.chat_turn("  How do I request annual leave? ", [])
    assert session.calls[0] == ("http://127.0.0.1:8124/api/ask", {"json": {"question": "How do I request annual leave?", "context": []}, "timeout": (5, 300)})
    expected = "Requests for annual leave should be submitted in the employee portal at least five working days in advance and are subject to manager approval."
    assert history == [{"role": "user", "content": "How do I request annual leave?"}, {"role": "assistant", "content": expected}]
    assert prompt == "" and "Leave And Attendance" in cards and "Annual leave" in cards and "leave-and-attendance.md" in cards
    # Plain-language label with the raw technical value kept visible.
    assert "Policy search (rag)" in cards and "No MCP tools were required" in cards
    assert "Technical route value: rag" in cards
    assert details["citations"][0]["source_path"] == "leave-and-attendance.md"
    assert details["route"] == "rag" and details["refusal"] is False
    ui.close()


def test_mcp_tool_activity_is_rendered_from_real_response_metadata():
    session = FakeSession(FakeResponse({"answer": "Your remaining leave balance is 12.5 days.", "citations": [], "route": "mcp", "refusal": False, "tools": ["get_my_leave_balance"]}))
    ui = ConnorGradioUI(session=session, gradio_module=FakeGradio)
    history, _prompt, cards, details = ui.chat_turn("What is my remaining leave balance?", [])
    assert history[-1]["content"] == "Your remaining leave balance is 12.5 days."
    assert "Authorized employee service (mcp)" in cards and "get_my_leave_balance" in cards
    assert details["tools"] == ["get_my_leave_balance"]
    ui.close()


def test_text_followup_sends_only_bounded_prior_chat_turns():
    session = FakeSession(FakeResponse({"answer": "Five working days.", "citations": [], "route": "rag", "refusal": False, "tools": []}))
    ui = ConnorGradioUI(session=session, gradio_module=FakeGradio)
    history = [{"role": "user", "content": "How do I request annual leave?"}, {"role": "assistant", "content": "Submit in the portal."}]
    result = ui.chat_turn("What is the notice period?", history)
    assert session.calls[0][1]["json"]["context"] == history
    assert result[0][-1]["content"] == "Five working days."
    ui.close()


def test_live_voice_session_forwards_raw_audio_and_context_to_guarded_voice_api():
    from notebooks.voice_sessions import VoiceSessionStore
    wav_bytes = make_wav()
    session = FakeSession(FakeResponse({
        "answer": "Annual leave requests need manager approval.", "transcript": "What about approval?",
        "citations": [{"title": "Leave And Attendance", "section": "Annual leave", "source_path": "leave-and-attendance.md"}],
        "route": "rag", "refusal": False, "tools": [],
        "audio_base64": base64.b64encode(wav_bytes).decode(), "audio_mime_type": "audio/wav",
    }))
    ui = ConnorGradioUI(session=session, gradio_module=FakeGradio)
    ui.voice_store = VoiceSessionStore(decoder=lambda _raw: type("Samples", (), {"size": 16000})(), turn_handler=ui._voice_turn)
    sid = ui.voice_store.create()
    raw = b"RIFF" + b"0" * 300
    ui.voice_store.process(sid, "1", raw, "audio/wav")
    url, kwargs = session.calls[0]
    assert url.endswith("/api/voice")
    assert kwargs["files"]["file"] == ("turn-1.wav", raw, "audio/wav")
    ui.voice_store.process(sid, "2", raw, "audio/wav")
    assert session.calls[1][1]["data"]["context_json"] == '[{"role": "user", "content": "What about approval?"}, {"role": "assistant", "content": "Annual leave requests need manager approval."}]'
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
    status, transcript, answer, activity, details, speech_path = ui.submit_audio(str(source))
    url, kwargs = session.calls[0]
    assert url == f"http://127.0.0.1:{os.environ.get('API_PORT', '8000')}/api/voice"
    assert kwargs["files"]["file"] == ("sample.m4a", b"human-recorded audio", "audio/mp4")
    assert transcript == "My laptop is broken." and answer == "Ticket created."
    assert details["citations"][0]["source_path"] == "it.md"
    assert Path(speech_path).read_bytes() == wav_bytes
    assert "completed" in status
    ui.close()


def test_api_and_upload_errors_are_visible_and_safe(tmp_path):
    failed = ConnorGradioUI(session=FakeSession(FakeResponse({"detail": "Request rejected"}, 422)), gradio_module=FakeGradio)
    history, _prompt, _cards, _details = failed.chat_turn("Question", [])
    assert "HTTP 422" in history[-1]["content"] and "Request rejected" in history[-1]["content"]
    failed.close()

    unavailable = ConnorGradioUI(session=FakeSession(error=requests.ConnectionError("secret")), gradio_module=FakeGradio)
    error_message = unavailable.chat_turn("Question", [])[0][-1]["content"]
    assert "unavailable" in error_message
    assert "secret" not in error_message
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
    assert "invalid response" in bad_json.submit_text("Question")[0]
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
    assert "response was invalid" in result[0]
    ui.close()


def test_launch_binds_all_interfaces_and_registers_live_routes_after_gradio_recreates_app(monkeypatch):
    monkeypatch.delenv("GRADIO_SERVER_PORT", raising=False)
    order = []
    original_launch = FakeBlocks.launch
    original_install = ConnorGradioUI._install_voice_routes
    def observed_launch(self, **kwargs):
        order.append(("launch", self.app if hasattr(self, "app") else None))
        return original_launch(self, **kwargs)
    def observed_install(self):
        order.append(("install", self.blocks.launch_args is not None))
        return original_install(self)
    monkeypatch.setattr(FakeBlocks, "launch", observed_launch)
    monkeypatch.setattr(ConnorGradioUI, "_install_voice_routes", observed_install)
    first = ui_module.launch_notebook_ui(gradio_module=FakeGradio)
    assert order[0][0] == "launch" and order[1] == ("install", True)
    first_blocks = FakeBlocks.instances[-1]
    assert isinstance(first, FakeBlocks)
    assert first_blocks.launch_args == {
        "inline": True, "share": True, "server_name": "0.0.0.0", "server_port": None,
        "prevent_thread_lock": True, "show_error": True, "debug": True, "quiet": False, "show_api": False,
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


def test_chat_events_are_chained_with_status_and_serialized():
    ui = ConnorGradioUI(api_url="http://127.0.0.1:8124", gradio_module=FakeGradio)
    buttons = [item for item in FakeGradioRegistry.items if getattr(item, "args", None) and item.args and item.args[0] == "Send"]
    assert buttons, "Send button not found"
    send = buttons[0]
    assert send.events, "Send has no click events"
    status_event = send.events[0]
    assert status_event.fn == ui._thinking_status
    assert status_event.kwargs.get("queue") is False
    assert len(status_event.chained) == 1
    chat_event = status_event.chained[0]
    assert chat_event.fn == ui.chat_turn
    assert chat_event.kwargs.get("concurrency_limit") == 1
    assert chat_event.kwargs.get("concurrency_id") == "connor-chat"
    textboxes = [item for item in FakeGradioRegistry.items if isinstance(item, Component) and item.kwargs.get("label") == "Message CONNOR"]
    assert textboxes and textboxes[0].events
    submit_status = textboxes[0].events[0]
    assert submit_status.fn == ui._thinking_status
    assert submit_status.chained and submit_status.chained[0].fn == ui.chat_turn
    assert submit_status.chained[0].kwargs.get("concurrency_id") == "connor-chat"


def test_duplicate_chat_requests_are_suppressed_before_any_api_call():
    ui = ConnorGradioUI(api_url="http://127.0.0.1:8124", gradio_module=FakeGradio, session=FakeSession())
    first_history, _p, _c, _d = ui.chat_turn("How do I request annual leave?", [])
    assert ui.session.calls, "first request must reach the API"
    api_calls = len(ui.session.calls)
    second = ui.chat_turn("How do I request annual leave?", [])
    assert len(ui.session.calls) == api_calls, "duplicate must not issue a second API call"
    assert "Still processing" in second[2]
    # A changed history length is a distinct key and must run normally.
    third_history, _p, _c, _d = ui.chat_turn("How do I request annual leave?", first_history)
    assert len(ui.session.calls) == api_calls + 1

"""Product-level contract tests for onboarding, help, visualization and honesty (Sections 5-6, 9-10).

Source-level checks that the notebook UI actually contains the intro message,
the plain-language help, the two-way visualization controls, friendly activity
labels with raw diagnostics preserved, and that readiness diagnostics report
the updated local prompt version.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
UI_SOURCE = (REPO / "notebooks" / "connor_gradio_demo.py").read_text(encoding="utf-8")
API_SOURCE = (REPO / "backend" / "app" / "api" / "main.py").read_text(encoding="utf-8")
RUNTIME_SOURCE = (REPO / "notebooks" / "runtime.py").read_text(encoding="utf-8")
VOICE_SESSIONS_SOURCE = (REPO / "notebooks" / "voice_sessions.py").read_text(encoding="utf-8")


def test_intro_is_one_assistant_message_with_one_click_playback():
    # Shown as the first assistant chat message (never a fake user message):
    assert 'value=[{"role": "assistant", "content": CONNOR_INTRO}]' in UI_SOURCE
    assert "CONNOR_INTRO = (" in UI_SOURCE
    # One-click spoken introduction: a real Gradio button whose server-side
    # handler posts to the local /api/tts route (browser never calls the API
    # directly); the Audio player is the autoplay-failure fallback.
    assert 'elem_id="connor-intro-play"' in UI_SOURCE
    assert 'elem_id="connor-intro-note"' in UI_SOURCE
    assert "def _play_introduction" in UI_SOURCE
    assert 'self._post("/api/tts", json={"text": CONNOR_INTRO})' in UI_SOURCE
    assert "autoplay=True" in UI_SOURCE
    assert "intro_play.click(self._play_introduction" in UI_SOURCE
    assert "fetch('/api/tts'" not in UI_SOURCE, "browser must not call the API directly"


def test_help_section_exists_in_plain_language():
    assert 'gr.Accordion("How CONNOR works", open=False)' in UI_SOURCE
    assert "HELP_TEXT = (" in UI_SOURCE
    for topic in (
        "Policy questions", "Personal questions", "Tickets", "Sources",
        "Refusals", "Voice states", "Guardrail refusal", "response approved",
        "rag", "mcp", "Listening", "Processing", "Speaking",
    ):
        assert topic in UI_SOURCE, topic


def test_activity_labels_are_plain_and_keep_raw_diagnostics():
    # Python metadata renderer:
    assert "ACTIVITY_LABELS = {" in UI_SOURCE
    for key in ("mcp", "rag", "ticket", "conversational", "validation",
                "safety", "scope", "authorization", "confirmation"):
        assert f'"{key}":' in UI_SOURCE, key
    # Raw technical route preserved for diagnostics:
    assert "Technical route value:" in UI_SOURCE
    # Friendly + raw in the JavaScript activity line:
    assert "window.__connorActivityLabel" in UI_SOURCE
    for key in ("mcp:", "rag:", "conversational:", "authorization:"):
        assert key in UI_SOURCE, key
    assert "Guardrail refusal" in UI_SOURCE and "response approved" in UI_SOURCE
    # Voice log non-error diagnostics go to the console, not the visible log:
    assert "console.log('[CONNOR voice] held transcript for confirmation'" in UI_SOURCE
    assert "console.log('[CONNOR voice] turn'" in UI_SOURCE
    # Server-side logs stay logs-only:
    assert "[CONNOR voice] health ready=" in UI_SOURCE
    assert "[CONNOR voice] session create request" in UI_SOURCE


def test_voice_visualization_states_and_barge_in_controls():
    # Real input-vs-output states on the status chip:
    for state in ("idle", "listening", "speaking", "processing", "error"):
        assert f'data-state="{state}"' in UI_SOURCE or f"'{state}'" in UI_SOURCE, state
    # Output analyser for CONNOR's audio (once per element, routed to destination):
    assert "createMediaElementSource" in UI_SOURCE
    assert "C.outAnalyser" in UI_SOURCE
    assert "C.outAnalyser.connect(C.outCtx.destination)" in UI_SOURCE
    assert "C.audio.__connorSource" in UI_SOURCE
    # Barge-in: mic stays live during playback and pending turns; only sustained
    # non-echo speech interrupts (setMicEnabled(false) still gates the intro
    # fetch and the low-confidence confirmation row):
    assert "function setMicEnabled" in UI_SOURCE
    assert "setMicEnabled(false)" in UI_SOURCE
    assert "resumeListening" in UI_SOURCE
    assert "speak to interrupt" in UI_SOURCE
    assert "barge-in" in UI_SOURCE
    assert "bargeSpeechMs" in UI_SOURCE
    assert "processBargeMs" in UI_SOURCE
    assert "Interrupted · listening" in UI_SOURCE
    # Echo protections: browser envelope gate plus the server-side transcript
    # check; the old hint copy stays gone (it advertised the echo-capturing path):
    assert "looksLikeEcho" in UI_SOURCE
    assert "is_echoed_reply" in VOICE_SESSIONS_SOURCE
    assert "Speak while CONNOR is talking to interrupt" not in UI_SOURCE
    # Stop and one-click replay controls exist:
    assert 'id="connor-voice-stop"' in UI_SOURCE
    assert 'id="connor-replay"' in UI_SOURCE
    assert "▶ Play reply once" in UI_SOURCE
    assert "function stopPlayback" in UI_SOURCE
    # Autoplay failure keeps the reply playable:
    assert "The browser blocked automatic playback" in UI_SOURCE
    # Confirmation flow in the browser:
    assert "needs_confirmation" in UI_SOURCE
    assert "function appendConfirmRow" in UI_SOURCE
    assert "fetch('/connor-voice/confirm'" in UI_SOURCE
    assert "Confirm & send" in UI_SOURCE and "Retry (discard)" in UI_SOURCE
    # Enter submits exactly one turn:
    assert "e.stopPropagation();" in UI_SOURCE


def test_readiness_reports_the_updated_local_prompt_version():
    assert '"answer_prompt_version": "grounded-local-v3"' in API_SOURCE
    assert '"grounded-local-v2"' not in API_SOURCE
    assert '"grounded-local-v2"' not in RUNTIME_SOURCE
    assert RUNTIME_SOURCE.count("grounded-local-v3") >= 3
    assert "grounded-local-v2" not in UI_SOURCE


def test_introduction_and_help_render_in_the_built_ui():
    """Behavior check with the FakeGradio harness: greeting, help, intro button."""
    from . import test_notebook_gradio_ui as ui_fakes  # same-directory test module

    from notebooks.connor_gradio_demo import CONNOR_INTRO, HELP_TEXT, ConnorGradioUI

    class _FakeResponse:
        status_code = 200
        ok = True

        def json(self):
            return {"answer": "x", "citations": [], "route": "rag", "refusal": False, "tools": []}

    class _FakeSession:
        def post(self, *args, **kwargs):
            return _FakeResponse()

    ui_fakes.FakeGradioRegistry.items.clear()
    ui = ConnorGradioUI(session=_FakeSession(), gradio_module=ui_fakes.FakeGradio)
    try:
        items = list(ui_fakes.FakeGradioRegistry.items)
        # Greeting is the first assistant message:
        chatbots = [c for c in items if type(c).__name__ == "Component" and "type" in c.kwargs and c.kwargs.get("type") == "messages"]
        assert chatbots, "chatbot component missing"
        assert chatbots[0].kwargs.get("value") == [{"role": "assistant", "content": CONNOR_INTRO}]
        # Help accordion present (label is positional on Accordion):
        accordions = [c for c in items if type(c).__name__ == "Container" and c.args and c.args[0] == "How CONNOR works"]
        assert accordions, "help accordion missing"
        # Intro button present and wired to the server-side TTS handler:
        intro_buttons = [c for c in items if c.kwargs.get("elem_id") == "connor-intro-play"]
        assert intro_buttons, "intro play button missing"
        assert intro_buttons[0].events, "intro button has no click handler"
        assert intro_buttons[0].events[0].fn.__name__ == "_play_introduction"
        # Spoken-introduction player (autoplay with manual fallback):
        audio_players = [c for c in items if c.kwargs.get("autoplay") is True]
        assert audio_players, "intro audio player missing"
        # Voice panel controls present in the raw HTML:
        panel = ConnorGradioUI._voice_panel_html()
        for marker in ("connor-voice-stop", "connor-replay", 'data-state="idle"',
                       "States: Idle", "barge-in"):
            assert marker in panel, marker
        assert HELP_TEXT.startswith("**How CONNOR works**")
    finally:
        ui.close()
        ui_fakes.FakeGradioRegistry.items.clear()


def test_play_introduction_synthesizes_locally_with_graceful_failure():
    """The intro handler posts to /api/tts server-side and degrades honestly."""
    import base64
    import io
    import wave as wave_mod

    from . import test_notebook_gradio_ui as ui_fakes

    from notebooks.connor_gradio_demo import CONNOR_INTRO, ConnorGradioUI

    def make_wav_bytes() -> bytes:
        output = io.BytesIO()
        with wave_mod.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00" * 160)
        return output.getvalue()

    class OkSession:
        def __init__(self):
            self.calls = []

        def post(self, url, **kwargs):
            self.calls.append((url, kwargs))

            class R:
                status_code = 200
                ok = True

                def json(self):
                    return {"audio_base64": base64.b64encode(make_wav_bytes()).decode("ascii"),
                            "audio_mime_type": "audio/wav"}

            return R()

    ui_fakes.FakeGradioRegistry.items.clear()
    session = OkSession()
    ui = ConnorGradioUI(session=session, gradio_module=ui_fakes.FakeGradio)
    try:
        path, note = ui._play_introduction()
        assert session.calls and session.calls[0][0].endswith("/api/tts")
        assert session.calls[0][1]["json"] == {"text": CONNOR_INTRO}
        assert path and Path(path).read_bytes().startswith(b"RIFF")
        assert "ready" in note.lower()
    finally:
        ui.close()
        ui_fakes.FakeGradioRegistry.items.clear()

    class FailSession:
        def post(self, url, **kwargs):
            class R:
                status_code = 503
                ok = False

                def json(self):
                    return {"detail": "Local speech synthesis is unavailable."}

                def text(self):
                    return '{"detail":"Local speech synthesis is unavailable."}'

            return R()

    ui = ConnorGradioUI(session=FailSession(), gradio_module=ui_fakes.FakeGradio)
    try:
        path, note = ui._play_introduction()
        assert path is None
        assert "unavailable" in note.lower() and "chat" in note.lower()
    finally:
        ui.close()

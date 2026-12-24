"""Voice correctness, male-voice verification and assistant-audio tests (Sections 2-4).

Covers the actual defects: ASR domain hints and low-confidence confirmation
(one utterance = one turn, transcripts never silently rewritten), the verified
male Kokoro voice, local-only TTS, and the /api/tts introduction route.
"""
from __future__ import annotations

import base64
from types import SimpleNamespace

import numpy as np
import pytest
from app.config import settings
from app.voice import local as voice_local

# Verified against the real Kokoro voice inventory shipped by the official
# kokoro-js package (registry.npmjs.org/kokoro-js@1.2.1 -> dist/kokoro.js,
# VOICES entries with gender:"Male", language:"en-us"). Every American-English
# male voice in that inventory is listed here; CONNOR must use one of them.
VERIFIED_MALE_EN_US_VOICES = {
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
    "am_michael", "am_onyx", "am_puck", "am_santa",
}


def test_default_voice_is_a_verified_male_kokoro_voice():
    assert settings.tts_voice in VERIFIED_MALE_EN_US_VOICES
    # The specific verified choice: am_michael = "Michael", en-us, gender Male.
    assert settings.tts_voice == "am_michael"
    # Must not regress to the previous female default.
    assert settings.tts_voice != "af_heart"


def test_tts_pipeline_receives_the_configured_voice(monkeypatch):
    seen = {}

    class FakePipeline:
        def __call__(self, text, voice, speed):
            seen["voice"] = voice
            yield None, None, np.array([0.1, -0.1], dtype=np.float32)

    class FakeSoundFile:
        @staticmethod
        def write(file, samples, rate, format, subtype):
            file.write(b"RIFF0000WAVE")

    monkeypatch.setattr(voice_local, "_tts_pipeline", lambda: FakePipeline())
    monkeypatch.setitem(__import__("sys").modules, "soundfile", FakeSoundFile())
    audio = voice_local.synthesize_wav("A redacted synthetic answer.")
    assert audio.startswith(b"RIFF")
    assert seen["voice"] == settings.tts_voice == "am_michael"


def test_long_answers_are_synthesized_up_to_the_raised_text_budget(monkeypatch):
    seen = {}

    class FakePipeline:
        def __call__(self, text, voice, speed):
            seen["len"] = len(text)
            yield None, None, np.array([0.1], dtype=np.float32)

    class FakeSoundFile:
        @staticmethod
        def write(file, samples, rate, format, subtype):
            file.write(b"RIFF0000WAVE")

    monkeypatch.setattr(voice_local, "_tts_pipeline", lambda: FakePipeline())
    monkeypatch.setitem(__import__("sys").modules, "soundfile", FakeSoundFile())
    long_text = "Answer sentence. " * 400  # well past the old 1500-char cap
    voice_local.synthesize_wav(long_text)
    assert 1500 < seen["len"] <= 4000


def test_asr_receives_domain_phrase_hints_and_disables_echo_chaining(monkeypatch):
    captured = {}

    class FakeModel:
        def transcribe(self, samples, **kwargs):
            captured.update(kwargs)
            return [SimpleNamespace(text="How do I request annual leave?", avg_logprob=-0.3)], object()

    monkeypatch.setattr(voice_local, "decode_audio", lambda _audio: np.ones(4000, dtype=np.float32))
    monkeypatch.setattr(voice_local, "_stt_model", lambda: FakeModel())
    transcript = voice_local.transcribe_audio(b"fake-audio")
    assert transcript == "How do I request annual leave?"
    # Domain hints actually delivered:
    prompt = captured.get("initial_prompt") or ""
    for phrase in ("annual leave", "leave balance", "leave request", "manager approval", "IT assets"):
        assert phrase in prompt, phrase
    hotwords = captured.get("hotwords") or []
    for phrase in ("annual leave", "leave balance", "leave request", "manager approval", "IT assets"):
        assert phrase in hotwords, phrase
    # Recency chaining off so the model cannot copy its own mangled output:
    assert captured.get("condition_on_previous_text") is False
    # Existing decoding contract preserved:
    assert captured.get("language") == "en"
    assert captured.get("beam_size") == 5
    assert captured.get("vad_filter") is True


def test_transcription_confidence_is_reported_for_confirmation(monkeypatch):
    class FakeModel:
        def __init__(self, logprob):
            self.logprob = logprob

        def transcribe(self, samples, **kwargs):
            segs = [SimpleNamespace(text="live, live balance", avg_logprob=self.logprob)]
            return segs, object()

    from app.api.main import CONFIRM_MIN_AVG_LOGPROB

    monkeypatch.setattr(voice_local, "decode_audio", lambda _audio: np.ones(4000, dtype=np.float32))

    monkeypatch.setattr(voice_local, "_stt_model", lambda: FakeModel(-1.6))
    text, confidence = voice_local.transcribe_audio_with_confidence(b"fake")
    assert text == "live, live balance"
    assert confidence is not None and confidence < CONFIRM_MIN_AVG_LOGPROB

    monkeypatch.setattr(voice_local, "_stt_model", lambda: FakeModel(-0.2))
    _text, confidence = voice_local.transcribe_audio_with_confidence(b"fake")
    assert confidence is not None and confidence > CONFIRM_MIN_AVG_LOGPROB
    # The convenience wrapper keeps the old str contract and refreshes confidence.
    monkeypatch.setattr(voice_local, "_stt_model", lambda: FakeModel(-0.4))
    assert voice_local.transcribe_audio(b"fake") == "live, live balance"
    assert voice_local.last_transcription_confidence() == pytest.approx(-0.4)


def test_segments_without_logprobabilities_never_block_the_turn(monkeypatch):
    class FakeModel:
        def transcribe(self, samples, **kwargs):
            return [SimpleNamespace(text="How do I request leave?")], object()

    monkeypatch.setattr(voice_local, "decode_audio", lambda _audio: np.ones(4000, dtype=np.float32))
    monkeypatch.setattr(voice_local, "_stt_model", lambda: FakeModel())
    text, confidence = voice_local.transcribe_audio_with_confidence(b"fake")
    assert text == "How do I request leave?"
    assert confidence is None
    assert voice_local.last_transcription_confidence() is None


def test_low_confidence_transcript_is_held_for_confirmation_without_workflow_or_tts(monkeypatch):
    from app.api import main as api

    workflow_calls = []
    tts_calls = []

    def fake_transcribe(_audio):
        voice_local._last_confidence.set(-1.5)  # what the real path computes
        return "I never leave"

    monkeypatch.setattr(voice_local, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(api, "_answer_question", lambda body: workflow_calls.append(body) or (_ for _ in ()).throw(AssertionError("workflow must not run")))
    monkeypatch.setattr(voice_local, "synthesize_wav", lambda text: tts_calls.append(text) or b"RIFF")

    transcript, result, speech = api._transcribe_and_speak(b"audio", "audio/wav", "question.wav")
    assert transcript == "I never leave"  # preserved verbatim, never rewritten
    assert isinstance(result, dict) and result["needs_confirmation"] is True
    assert result["transcript"] == "I never leave"
    assert speech == b""
    assert workflow_calls == [] and tts_calls == []


def test_confident_transcript_still_runs_the_guarded_workflow_and_tts(monkeypatch):
    from app.api import main as api

    def fake_transcribe(_audio):
        voice_local._last_confidence.set(-0.2)
        return "How do I request annual leave?"

    monkeypatch.setattr(voice_local, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(api, "_answer_question", lambda body: SimpleNamespace(
        answer="Submit in the portal.", citations=[], route="rag", refusal=False,
        tools=[], generation_error=None, model_dump=lambda: {
            "answer": "Submit in the portal.", "citations": [], "route": "rag",
            "refusal": False, "tools": [], "generation_error": None, "generation_path": "extractive",
        }))
    monkeypatch.setattr(voice_local, "synthesize_wav", lambda text: b"RIFF-fake-WAVE")

    transcript, result, speech = api._transcribe_and_speak(b"audio", "audio/wav", "question.wav")
    assert transcript == "How do I request annual leave?"
    assert result.route == "rag" and speech == b"RIFF-fake-WAVE"


def test_voice_endpoint_returns_confirmation_payload_without_audio(monkeypatch):
    from app.api import main as api
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api, "_transcribe_and_speak", lambda *a, **k: (
        "live, live balance",
        {"transcript": "live, live balance", "needs_confirmation": True},
        b"",
    ))
    client = TestClient(api.app)
    response = client.post(
        "/api/voice",
        files={"file": ("question.wav", b"RIFF" + b"\x00" * 200, "audio/wav")},
        data={"context_json": "[]"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["needs_confirmation"] is True
    assert payload["transcript"] == "live, live balance"
    assert payload["answer"] == "" and payload["audio_base64"] == ""
    assert payload["route"] == "confirmation"


def test_api_tts_route_synthesizes_locally_and_redacts(monkeypatch):
    from app.api import main as api
    from fastapi.testclient import TestClient

    seen = []

    def fake_synth(text):
        seen.append(text)
        return b"RIFF-fake-WAVE"

    monkeypatch.setattr(voice_local, "synthesize_wav", fake_synth)
    client = TestClient(api.app)
    response = client.post("/api/tts", json={"text": "Contact jane@example.com about leave."})
    assert response.status_code == 200
    payload = response.json()
    assert payload["audio_mime_type"] == "audio/wav"
    assert base64.b64decode(payload["audio_base64"], validate=True).startswith(b"RIFF")
    assert len(seen) == 1
    assert "jane@example.com" not in seen[0], "TTS must receive only redacted text"


def test_api_tts_failures_are_stage_specific(monkeypatch):
    from app.api import main as api
    from fastapi.testclient import TestClient

    client = TestClient(api.app)
    assert client.post("/api/tts", json={"text": "   "}).status_code == 422

    def broken_synth(_text):
        raise RuntimeError("Local speech synthesis failed; no remote service fallback is configured")

    monkeypatch.setattr(voice_local, "synthesize_wav", broken_synth)
    response = client.post("/api/tts", json={"text": "Hello there."})
    assert response.status_code == 503
    assert "synthesis" in response.json()["detail"].lower()


def test_retrieval_threshold_defaults_to_settings_and_can_be_overridden(monkeypatch):
    """Production default stays 0.42; sandboxes calibrate via settings/env."""
    from app.config import settings as app_settings
    from app.rag import service as rag_service

    assert app_settings.retrieval_min_score == 0.42  # unchanged production default

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            class R:
                def fetchall(self):
                    return [
                        ("Leave", "Annual", "content-a", "leave.md", "hash-a", 0.30),
                        ("Noise", "Other", "content-b", "noise.md", "hash-b", 0.10),
                    ]
            return R()

    monkeypatch.setattr(rag_service.psycopg, "connect", lambda *a, **k: FakeConn())
    monkeypatch.setattr(rag_service, "register_vector", lambda conn: None)
    monkeypatch.setattr(rag_service, "embed", lambda q: [0.0] * 384)
    monkeypatch.setattr(rag_service.settings, "retrieval_min_score", 0.18)
    kept = rag_service.retrieve("annual leave")
    assert [row["title"] for row in kept] == ["Leave"], "settings threshold gates evidence"
    monkeypatch.setattr(rag_service.settings, "retrieval_min_score", 0.42)
    assert rag_service.retrieve("annual leave") == [], "production default still strict"
    # Explicit threshold still wins over settings and stays validated:
    assert len(rag_service.retrieve("annual leave", threshold=0.05)) == 2
    with pytest.raises(ValueError, match="cosine"):
        rag_service.retrieve("annual leave", threshold=2.0)


def test_ask_response_exposes_generation_path_in_the_api_schema(monkeypatch):
    from app.api import main as api
    from fastapi.testclient import TestClient

    client = TestClient(api.app)
    # Conversational: no external dependencies at all.
    response = client.post("/api/ask", json={"question": "Hello"})
    assert response.status_code == 200
    assert response.json()["generation_path"] == "conversational"
    # Guardrail refusal:
    response = client.post("/api/ask", json={"question": "capital of France"})
    assert response.status_code == 200
    assert response.json()["refusal"] is True
    assert response.json()["generation_path"] == "guardrail"
    # Out-of-scope refusal keeps its plain answer and no tools:
    payload = response.json()
    assert payload["tools"] == [] and "HR and IT" in payload["answer"]


def test_voice_session_confirmation_flow_commits_exact_transcript():
    from notebooks.voice_sessions import VoiceSessionStore

    observed = []
    store = VoiceSessionStore(
        decoder=lambda raw: SimpleNamespace(size=4000),
        turn_handler=lambda *a: {"transcript": "live, live balance", "needs_confirmation": True, "answer": "", "citations": [], "tools": []},
        confirm_handler=lambda text, context: observed.append((text, list(context))) or {
            "transcript": text, "answer": "Your balance is 12.5 days.", "citations": [], "tools": [],
        },
    )
    sid = store.create()
    raw = b"OggS" + b"x" * 300
    held = store.process(sid, "1", raw, "audio/ogg")
    assert held["needs_confirmation"] is True
    # Held transcript is NOT committed to the conversation yet:
    assert store.confirm(sid, "live, live balance")["answer"] == "Your balance is 12.5 days."
    assert observed and observed[0][0] == "live, live balance"
    # The confirmed exchange now lives in session context:
    again = store.process(sid, "2", raw, "audio/ogg")  # handler returns held again; context now includes prior turns
    assert again["needs_confirmation"] is True
    store.close()


def test_voice_session_rejects_invalid_confirmation():
    from notebooks.voice_sessions import VoiceSessionStore

    store = VoiceSessionStore(decoder=lambda raw: SimpleNamespace(size=4000), turn_handler=lambda *a: {})
    sid = store.create()
    with pytest.raises(ValueError, match="invalid"):
        store.confirm(sid, "")
    with pytest.raises(ValueError, match="expired"):
        store.confirm("missing", "hello")
    store.close()

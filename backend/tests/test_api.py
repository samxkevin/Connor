import base64

from fastapi.testclient import TestClient
from app.api import main as api
from app.agent.workflow import build_graph

client = TestClient(api.app)


def test_api_rejects_invalid_request_payloads():
    assert client.post("/api/ask", json={}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 2001}).status_code == 422


def test_optional_demo_gate_is_not_employee_authentication(monkeypatch):
    monkeypatch.setattr(api.settings, "demo_access_token", "demo-secret")
    assert client.post("/api/ask", json={"question": "How do I request leave?"}).status_code == 401
    assert client.post(
        "/api/ask",
        headers={"Authorization": "Bearer incorrect-token"},
        json={"question": "Tell me a pasta recipe"},
    ).status_code == 401
    assert client.post("/api/voice").status_code == 401
    assert client.post("/api/voice", headers={"Authorization": "Bearer incorrect-token"}).status_code == 401
    response = client.post(
        "/api/ask",
        headers={"Authorization": "Bearer demo-secret"},
        json={"question": "Tell me a pasta recipe"},
    )
    assert response.status_code == 200 and response.json()["route"] == "scope"


def test_per_ip_demo_request_limit(monkeypatch):
    api._request_times.clear()
    monkeypatch.setattr(api.settings, "demo_access_token", None)
    monkeypatch.setattr(api.settings, "demo_rate_limit_per_minute", 1)
    assert client.post("/api/ask", json={"question": "Tell me a pasta recipe"}).status_code == 200
    limited = client.post("/api/ask", json={"question": "Tell me another pasta recipe"})
    assert limited.status_code == 429 and limited.headers["retry-after"] == "60"
    api._request_times.clear()


def test_readiness_fails_when_database_dependency_is_unavailable(monkeypatch):
    import psycopg
    monkeypatch.setattr(
        psycopg,
        "connect",
        lambda *args, **kwargs: (_ for _ in ()).throw(ConnectionError("synthetic unavailable DB")),
    )
    response = client.get("/health/ready")
    assert response.status_code == 503
    assert client.get("/health/live").status_code == 200


def test_api_out_of_scope_response_uses_graph_and_schema():
    response = client.post("/api/ask", json={"question": "Tell me a pasta recipe"})
    assert response.status_code == 200
    assert response.json()["route"] == "scope" and response.json()["refusal"] is True


def test_api_accepts_bounded_conversation_context_and_rejects_oversized_history():
    assert client.post("/api/ask", json={"question": "What about the notice period?", "context": [{"role": "bad", "content": "x"}]}).status_code == 422
    assert client.post("/api/ask", json={"question": "What about the notice period?", "context": [{"role": "user", "content": "x"} for _ in range(7)]}).status_code == 422


def test_api_client_cannot_override_fixed_employee_via_header(monkeypatch):
    called = []
    graph = build_graph(
        mcp_call=lambda name, args: called.append((name, args)) or {"found": True, "leave_days": "12.5"}
    )
    monkeypatch.setattr(api, "_graph", lambda: graph)
    response = client.post(
        "/api/ask",
        headers={"X-Demo-Employee": "E103"},
        json={"question": "How many leave days do I have?", "employee_id": "E103", "user_id": "E103"},
    )
    assert response.status_code == 200 and "12.5" in response.json()["answer"]
    assert called == [("get_my_leave_balance", {})]


def test_question_cannot_request_a_different_employee_even_with_spoofed_header(monkeypatch):
    called = []
    monkeypatch.setattr(api, "_graph", lambda: build_graph(mcp_call=lambda *args: called.append(args)))
    response = client.post(
        "/api/ask",
        headers={"X-Demo-Employee": "E102"},
        json={"question": "How many leave days does E103 have left?"},
    )
    assert response.status_code == 200
    assert response.json()["route"] == "authorization" and not called


def test_cors_allows_configured_local_frontend_origin():
    response = client.options(
        "/api/ask",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_voice_rejects_unsupported_audio_type_before_model_load():
    response = client.post("/api/voice", files={"file": ("q.bin", b"not audio", "application/octet-stream")})
    assert response.status_code == 415


def test_voice_rejects_empty_audio():
    response = client.post("/api/voice", files={"file": ("q.wav", b"", "audio/wav")})
    assert response.status_code == 400


def test_voice_request_size_is_rejected_before_multipart_parsing():
    response = client.post(
        "/api/voice",
        headers={
            "Content-Length": str(api.MAX_AUDIO_BYTES + 1024 * 1024 + 10),
            "Content-Type": "multipart/form-data; boundary=x",
        },
        content=b"--x--",
    )
    assert response.status_code == 413


def test_voice_processing_failure_is_safe_and_explicit(monkeypatch):
    monkeypatch.setattr(
        api,
        "_transcribe_and_speak",
        lambda *args: (_ for _ in ()).throw(RuntimeError("private model traceback")),
    )
    response = client.post("/api/voice", files={"file": ("q.wav", b"RIFFfake", "audio/wav")})
    assert response.status_code == 503
    assert "private model traceback" not in response.text
    assert "Local voice processing is unavailable" in response.json()["detail"]


def test_voice_asr_and_tts_failures_have_actionable_stage_specific_errors(monkeypatch):
    for failure, expected in [
        ("Local speech recognition failed during inference", "recognition"),
        ("Local speech synthesis failed; no remote service fallback is configured", "synthesis"),
    ]:
        monkeypatch.setattr(api, "_transcribe_and_speak", lambda *args, message=failure: (_ for _ in ()).throw(RuntimeError(message)))
        response = client.post("/api/voice", files={"file": ("q.wav", b"RIFFfake", "audio/wav")})
        assert response.status_code == 503
        assert expected in response.json()["detail"].lower()
        assert failure not in response.text


def test_tts_receives_only_redacted_answer(monkeypatch):
    from app.voice import local as voice_local

    observed = {}
    graph_questions = []
    monkeypatch.setattr(voice_local, "transcribe_audio", lambda _audio: "How do I ask HR?")
    def guarded_answer(body):
        graph_questions.append(body.question)
        return api.AskResponse(
            answer="Contact jane@example.com for HR help.",
            citations=[],
            route="rag",
            refusal=False,
            tools=[],
        )

    monkeypatch.setattr(api, "_answer_question", guarded_answer)

    def fake_tts(text):
        observed["text"] = text
        return b"RIFFfake-WAVE"

    monkeypatch.setattr(voice_local, "synthesize_wav", fake_tts)
    transcript, result, audio = api._transcribe_and_speak(b"audio", "audio/wav", "question.wav")
    assert transcript == "How do I ask HR?" and audio == b"RIFFfake-WAVE"
    assert graph_questions == ["How do I ask HR?"]
    assert "jane@example.com" not in observed["text"]
    assert "[REDACTED EMAIL]" in observed["text"]


def test_voice_response_redacts_transcript_and_answer(monkeypatch):
    result = api.AskResponse(
        answer="Safe answer [REDACTED EMAIL]",
        citations=[],
        route="rag",
        refusal=False,
        tools=[],
    )
    monkeypatch.setattr(api, "_transcribe_and_speak", lambda *args: ("contact jane@example.com", result, b"RIFFfake-WAVE"))
    response = client.post("/api/voice", files={"file": ("q.wav", b"RIFFfake", "audio/wav")})
    assert response.status_code == 200
    body = response.json()
    assert "jane@example.com" not in body["transcript"]
    assert "jane@example.com" not in body["answer"]
    assert base64.b64decode(body["audio_base64"]) == b"RIFFfake-WAVE"
    assert body["audio_mime_type"] == "audio/wav"

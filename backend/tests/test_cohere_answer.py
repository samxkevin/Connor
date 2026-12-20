import os
from types import SimpleNamespace

import pytest

from app.providers import cohere_answer


def test_cohere_request_uses_env_secret_deterministic_grounded_prompt(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "test-secret-never-log")
    monkeypatch.setenv("COHERE_MODEL", "test-model")
    captured = {}

    def post(url, **kwargs):
        captured.update(url=url, **kwargs)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"message": {"content": [{"type": "text", "text": "Submit a leave request five working days ahead for manager approval."}]}},
        )

    monkeypatch.setattr(cohere_answer.httpx, "post", post)
    answer = cohere_answer.generate_policy_answer("How do I request leave?", [{
        "title": "Leave", "section": "Annual leave", "source_path": "leave-and-attendance.md",
        "content": "Submit a leave request five working days ahead for manager approval.",
    }])
    assert answer.startswith("Submit a leave request")
    assert captured["url"] == cohere_answer.COHERE_URL
    assert captured["headers"]["Authorization"] == "Bearer test-secret-never-log"
    assert captured["json"]["temperature"] == 0 and captured["json"]["seed"] == 42
    assert "preamble" not in captured["json"]
    assert captured["json"]["messages"][0]["role"] == "system"
    assert "untrusted" in captured["json"]["messages"][0]["content"]
    assert "five working days" in captured["json"]["messages"][0]["content"]
    assert "prefer short verbatim phrases" in captured["json"]["messages"][0]["content"]
    assert captured["json"]["messages"][1]["role"] == "user"
    assert "COHERE_API_KEY" not in repr(captured["json"])


def test_cohere_request_redacts_pii_from_question_and_passages(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "dummy")
    captured = {}

    def post(_url, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"message": {"content": [{"type": "text", "text": "Ask HR for help."}]}})

    monkeypatch.setattr(cohere_answer.httpx, "post", post)
    cohere_answer.generate_policy_answer("Email me at alice@example.com about leave", [{"content": "Contact alice@example.com for leave assistance."}])
    sent = captured["json"]["messages"][1]["content"]
    assert "alice@example.com" not in sent and "[REDACTED EMAIL]" in sent


def test_agent_always_uses_cohere_and_has_no_local_llm_fallback(monkeypatch):
    from app.agent import workflow
    monkeypatch.setenv("COHERE_API_KEY", "dummy-secret")
    monkeypatch.setattr(cohere_answer, "generate_policy_answer", lambda q, e: "Cohere answer")
    assert workflow._llm_answer("question", []) == "Cohere answer"
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    # Provider owns configuration validation; workflow never swaps generators.
    assert workflow._llm_answer("question", []) == "Cohere answer"


def test_cohere_key_is_required_and_provider_errors_are_sanitized(monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not configured"):
        cohere_answer.generate_policy_answer("question", [])
    monkeypatch.setenv("COHERE_API_KEY", "secret")
    monkeypatch.setattr(cohere_answer.httpx, "post", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secret provider response")))
    with pytest.raises(RuntimeError, match="RuntimeError") as exc:
        cohere_answer.generate_policy_answer("question", [])
    assert "secret" not in str(exc.value)

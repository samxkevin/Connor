"""The active answer path must be local, credential-free and still guarded.

Cohere (or any remote inference provider) must not exist in this build. When
the local instruction-tuned generator cannot run, answers are composed by the
grounded extractive fallback and still pass the workflow's grounding, citation
and refusal gates.
"""
from __future__ import annotations

import importlib.util
import re

from app.agent import workflow
from app.agent.workflow import answer_is_grounded, build_graph
from app.providers import extractive, local_llm

LEAVE_EVIDENCE = [
    {
        "title": "Leave And Attendance",
        "section": "Annual leave",
        "source_path": "leave-and-attendance.md",
        "content": (
            "Full-time employees receive 18 annual leave days per calendar year, prorated for their "
            "start date. Requests should be submitted in the employee portal at least five working "
            "days in advance and are subject to manager approval. Balances shown in the employee "
            "system are authoritative. Unused days carry over up to five days, subject to local law."
        ),
    },
    {
        "title": "Sick Leave",
        "section": "Reporting illness",
        "source_path": "sick-leave.md",
        "content": (
            "Employees who are unwell should notify their manager before their scheduled start time "
            "where practical and record the absence in the employee portal. A medical certificate "
            "may be requested for absences exceeding three consecutive working days."
        ),
    },
]


def test_no_remote_answer_provider_module_exists():
    assert importlib.util.find_spec("app.providers.cohere_answer") is None
    providers_dir = workflow.__file__.replace("agent/workflow.py", "providers")
    import pathlib
    for path in pathlib.Path(providers_dir).glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "api.cohere.com" not in source, f"{path.name} references a remote inference endpoint"
        assert "COHERE_API_KEY" not in source, f"{path.name} reads a remote provider credential"


def test_workflow_composes_policy_answer_through_local_provider(monkeypatch):
    monkeypatch.setattr(
        local_llm, "generate_policy_answer",
        lambda question, evidence: (
            "Requests should be submitted in the employee portal at least five working days in "
            "advance and are subject to manager approval."
        ),
    )
    graph = build_graph(retriever=lambda query: LEAVE_EVIDENCE, mcp_call=lambda name, args: {})
    result = graph.invoke({"question": "How do I request annual leave?"})
    assert result["route"] == "rag" and result["refusal"] is False
    assert "employee portal" in result["answer"]
    assert any(c["source_path"] == "leave-and-attendance.md" for c in result["citations"])


def test_local_generator_failure_uses_grounded_extractive_fallback(monkeypatch):
    def explode(question, evidence):
        raise RuntimeError("local model weights are unavailable in this runtime")

    monkeypatch.setattr(local_llm, "generate_policy_answer", explode)
    graph = build_graph(retriever=lambda query: LEAVE_EVIDENCE, mcp_call=lambda name, args: {})
    result = graph.invoke({"question": "How do I request annual leave?"})
    assert result["route"] == "rag" and result["refusal"] is False, result
    answer = result["answer"]
    # The fallback answer must be verbatim policy text, including the required
    # portal / notice / approval regression terms.
    for term in ("annual leave", "employee portal", "five working days", "manager approval"):
        assert term in answer
    assert answer_is_grounded(answer, LEAVE_EVIDENCE)
    assert any(
        c["source_path"] == "leave-and-attendance.md" and c["section"] == "Annual leave"
        for c in result["citations"]
    )
    # Every emitted sentence exists verbatim in the retrieved evidence.
    source = " ".join(item["content"] for item in LEAVE_EVIDENCE)
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        assert sentence in source, f"non-verbatim fallback sentence: {sentence}"


def test_extractive_fallback_returns_empty_when_nothing_matches():
    unrelated = [{"title": "T", "section": "S", "source_path": "x.md",
                  "content": "Company vehicles must display a parking permit on weekdays."}]
    assert extractive.generate_extractive_answer("quantum blockchain investment advice", unrelated) == ""
    assert extractive.generate_extractive_answer("How do I request annual leave?", []) == ""


def test_extractive_fallback_refuses_partially_related_unsupported_question():
    # The leave chunk mentions "annual leave", but a cash-payout-on-resignation
    # question has several terms the evidence never addresses: refuse.
    assert extractive.generate_extractive_answer(
        "What is the annual-leave cash payout rule when an employee resigns?",
        LEAVE_EVIDENCE,
    ) == ""
    graph = build_graph(retriever=lambda query: LEAVE_EVIDENCE, mcp_call=lambda name, args: {})
    result = graph.invoke({"question": "What is the annual-leave cash payout rule when an employee resigns?"})
    assert result["refusal"] is True
    assert result["generation_error"] in {"empty_response", "ungrounded_answer"}


def test_empty_generation_is_refused_with_sanitized_diagnostic(monkeypatch):
    monkeypatch.setattr(extractive, "generate_extractive_answer", lambda q, e: "")
    monkeypatch.setattr(local_llm, "generate_policy_answer", lambda q, e: (_ for _ in ()).throw(RuntimeError("boom internal detail")))
    graph = build_graph(retriever=lambda query: LEAVE_EVIDENCE, mcp_call=lambda name, args: {})
    result = graph.invoke({"question": "How do I request annual leave?"})
    assert result["refusal"] is True
    assert result["generation_error"] in {"generation_failed", "empty_response"}
    assert "boom internal detail" not in result["answer"]


def test_generation_exception_diagnostic_never_leaks_exception_text(monkeypatch):
    def raise_category(question, evidence):
        raise RuntimeError("provider body with secret-token (category=local_model_unavailable)")

    monkeypatch.setattr(local_llm, "generate_policy_answer", raise_category)
    # Bypass the fallback wrapper by calling compose via a direct model.
    graph = build_graph(retriever=lambda query: LEAVE_EVIDENCE, model=lambda q, e: raise_category(q, e),
                        mcp_call=lambda name, args: {})
    result = graph.invoke({"question": "How do I request annual leave?"})
    assert result["refusal"] is True
    assert result["generation_error"] == "local_model_unavailable"
    assert "secret-token" not in result["answer"]


def test_llm_answer_wrapper_never_propagates_local_failure(monkeypatch):
    monkeypatch.setattr(local_llm, "generate_policy_answer", lambda q, e: (_ for _ in ()).throw(MemoryError("no room")))
    answer = workflow._llm_answer("How do I request annual leave?", LEAVE_EVIDENCE)
    assert "employee portal" in answer  # extractive fallback produced verbatim text

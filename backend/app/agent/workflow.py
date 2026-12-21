"""Auditable LangGraph orchestration for guarded policy, employee and ticket requests."""
from __future__ import annotations
import re
import math
from typing import TypedDict, Any, Callable
from langgraph.graph import StateGraph, START, END
from app.guardrails.policy import (
    normalize, injection_detected, in_scope, redact_pii, requested_employee_ids,
)
from app.rag.service import retrieve
from app.config import settings

class State(TypedDict, total=False):
    question: str
    context: list[dict[str, str]]
    answer: str
    citations: list[dict[str, str]]
    route: str
    intent: str
    refusal: bool
    tools: list[str]
    evidence: list[dict[str, Any]]
    generation_error: str | None


def _llm_answer(question: str, evidence: list[dict]) -> str:
    """Compose policy answers with the local instruction-tuned generator.

    Remote inference is never used. If the local model cannot load or generate
    (missing runtime, insufficient memory, or unavailable weights), a guarded
    extractive fallback builds the answer verbatim from the retrieved passages.
    compose_policy still applies grounding, numeric/date, citation and refusal
    checks to whatever this returns.
    """
    try:
        from app.providers.local_llm import generate_policy_answer
        return generate_policy_answer(question, evidence)
    except Exception as exc:  # local generator unavailable or failed
        import logging
        logging.getLogger(__name__).warning(
            "local generator unavailable (%s); using grounded extractive fallback",
            type(exc).__name__,
        )
        from app.providers.extractive import generate_extractive_answer
        return generate_extractive_answer(question, evidence)


_STOPWORDS = {"about", "after", "also", "been", "being", "between", "from", "have", "into", "more", "only", "other", "should", "their", "there", "these", "they", "this", "those", "under", "using", "were", "when", "where", "which", "while", "with", "would", "your", "must", "than", "then", "that", "them", "will", "what", "does", "days", "day", "policy", "employee", "employees"}

def _stem(word: str) -> str:
    for suffix in ("ingly", "edly", "ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word

def _condition_markers(sentence: str) -> set[str]:
    text = sentence.lower()
    markers=set()
    optional=bool(re.search(r"\b(?:optional|not required|need not|does not require)\b",text))
    prohibited=bool(re.search(r"\b(?:prohibited|forbidden|not allowed|not permitted|must not|cannot)\b",text))
    if optional: markers.add("optional")
    elif re.search(r"\b(?:required|mandatory|must|shall)\b",text): markers.add("required")
    if prohibited: markers.add("prohibited")
    elif re.search(r"\b(?:allowed|permitted|may)\b",text): markers.add("allowed")
    return markers

def evidence_conflicts(question: str, evidence: list[dict]) -> bool:
    """Flag narrow numeric/date and required-vs-optional conflicts on shared query topics."""
    query_terms = {_stem(token) for token in re.findall(r"[a-z]{4,}", question.lower()) if token not in _STOPWORDS}
    claims=[]; conditions=[]
    for item in evidence:
        for sentence in re.split(r"(?<=[.!?])\s+", str(item.get("content", ""))):
            nums = tuple(re.findall(r"\b\d+(?:\.\d+)?\b", sentence))
            terms = {_stem(token) for token in re.findall(r"[a-z]{4,}", sentence.lower()) if token not in _STOPWORDS}
            relevant = terms & query_terms
            if len(relevant) >= 2:
                if nums: claims.append((relevant, nums))
                markers=_condition_markers(sentence)
                if markers: conditions.append((relevant,markers))
    for index,(terms_left,numbers_left) in enumerate(claims):
        for terms_right,numbers_right in claims[index+1:]:
            if len(terms_left & terms_right)>=2 and set(numbers_left)!=set(numbers_right): return True
    opposites=({"required","optional"},{"allowed","prohibited"})
    for index,(terms_left,markers_left) in enumerate(conditions):
        for terms_right,markers_right in conditions[index+1:]:
            if len(terms_left & terms_right)>=2 and any(pair <= markers_left | markers_right and bool(pair & markers_left) and bool(pair & markers_right) for pair in opposites):
                return True
    return False


def _claim_tokens(text: str) -> set[str]:
    return {_stem(t) for t in re.findall(r"[a-z]{4,}", text.lower()) if t not in _STOPWORDS}

_NUMBER_WORDS = {word: str(number) for number, word in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"))}
_NUMBER_WORDS.update({"first":"1", "second":"2", "third":"3", "fourth":"4", "fifth":"5", "sixth":"6", "seventh":"7", "eighth":"8", "ninth":"9", "tenth":"10"})

def _literal_numbers(text: str) -> set[str]:
    literals = set(re.findall(r"\b\d+(?:\.\d+)?\b", text.lower()))
    literals.update(_NUMBER_WORDS[word] for word in re.findall(r"\b(?:" + "|".join(_NUMBER_WORDS) + r")\b", text.lower()))
    return literals

_MONTHS = r"january|february|march|april|may|june|july|august|september|october|november|december"
def _date_literals(text: str) -> set[str]:
    patterns = [rf"\b(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b", rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS})(?:\s+\d{{4}})?\b", r"\b\d{4}-\d{2}-\d{2}\b"]
    return {match.group(0).lower() for pattern in patterns for match in re.finditer(pattern, text, re.I)}

def answer_is_grounded(answer: str, evidence: list[dict]) -> bool:
    """Conservative sentence-level lexical gate, not semantic proof of entailment.

    Checking each sentence independently prevents a long supported sentence from
    diluting an unsupported adjacent claim. Numeric literals and common number words
    must occur in retrieved evidence; explicit dates must match as whole date phrases.
    This remains a heuristic, not entailment.
    """
    source = " ".join(str(item.get("content", "")) for item in evidence).lower()
    if not _literal_numbers(answer) <= _literal_numbers(source) or not _date_literals(answer) <= _date_literals(source):
        return False
    source_tokens = _claim_tokens(source)
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", answer) if part.strip()]
    if not sentences:
        return False
    for sentence in sentences:
        tokens = _claim_tokens(sentence)
        if not tokens or len(tokens & source_tokens) / len(tokens) < 0.75:
            return False
    return True

def _answer_citations(answer: str, evidence: list[dict]) -> list[dict[str, str]]:
    """Return only sources with direct lexical support for at least one answer sentence."""
    answer_claims = [_claim_tokens(s) for s in re.split(r"(?<=[.!?])\s+", answer) if _claim_tokens(s)]
    result = []
    for item in evidence:
        source_tokens = _claim_tokens(str(item.get("content", "")))
        if any(claim and len(claim & source_tokens) / len(claim) >= 0.75 for claim in answer_claims):
            result.append({"title": str(item.get("title", "")), "section": str(item.get("section", "")), "source_path": str(item.get("source_path") or item.get("title", "unknown source"))})
    return result


def build_graph(retriever: Callable = retrieve, model: Callable = _llm_answer, mcp_call: Callable | None = None):
    """Compile explicit nodes and conditional routes; collaborators can be injected for unit tests."""
    def validate(state: State):
        raw = state.get("question", "")
        if not isinstance(raw, str):
            return {"answer": "Please enter a text question.", "refusal": True, "route": "validation"}
        question = normalize(raw)
        if not question or len(question) > 2000:
            return {"question": question, "answer": "Please enter a valid question under 2,000 characters.", "refusal": True, "route": "validation"}
        raw_context = state.get("context", [])
        if not isinstance(raw_context, list) or len(raw_context) > 6:
            return {"question": question, "answer": "Conversation context was invalid; please start a new conversation.", "refusal": True, "route": "validation"}
        context: list[dict[str, str]] = []
        for turn in raw_context:
            if not isinstance(turn, dict) or turn.get("role") not in {"user", "assistant"} or not isinstance(turn.get("content"), str):
                return {"question": question, "answer": "Conversation context was invalid; please start a new conversation.", "refusal": True, "route": "validation"}
            text = normalize(turn["content"])
            if len(text) > 1000:
                return {"question": question, "answer": "Conversation context was too long; please start a new conversation.", "refusal": True, "route": "validation"}
            context.append({"role": turn["role"], "content": redact_pii(text)})
        if sum(len(turn["content"]) for turn in context) > 3000:
            return {"question": question, "answer": "Conversation context was too long; please start a new conversation.", "refusal": True, "route": "validation"}
        return {"question": question, "context": context, "citations": [], "tools": [], "refusal": False}

    def injection(state: State):
        history_injection = any(turn["role"] == "user" and injection_detected(turn["content"]) for turn in state.get("context", []))
        if injection_detected(state["question"]) or history_injection:
            return {"answer": "I can’t help bypass safeguards or access restricted information.", "refusal": True, "route": "safety"}
        return {}

    def contextual_query(state: State) -> str:
        question = state["question"]
        if in_scope(question):
            return question
        recent = state.get("context", [])[-4:]
        history = " ".join(turn["content"] for turn in recent)
        return (history + " Follow-up question: " + question).strip() if history else question

    def scope(state: State):
        if not in_scope(state["question"]) and not in_scope(contextual_query(state)):
            return {"answer": "I can help with workplace HR and IT topics. Please ask an HR or IT-related question.", "refusal": True, "route": "scope"}
        ids = requested_employee_ids(state["question"])
        if ids and settings.demo_employee_id.upper() not in ids:
            return {"answer": "I can only access the authenticated employee’s own demo records.", "refusal": True, "route": "authorization"}
        return {}

    def classify(state: State):
        # Intent is decided from the CURRENT question only. History must never
        # reclassify a new follow-up (e.g. a prior balance lookup would
        # otherwise hijack "How far in advance must I submit it?" back into
        # the leave-balance tool). Context is still used for scope gating and
        # for the retrieval query itself.
        q = state["question"].lower().strip()
        if any(phrase in q for phrase in ("create a ticket", "create ticket", "create a helpdesk ticket", "create helpdesk ticket", "open a ticket", "raise a ticket")):
            return {"intent": "ticket"}
        if any(phrase in q for phrase in ("leave balance", "days do i have", "days does e102", "how much leave do i have", "remaining leave", "leave days do i have", "many leave days")):
            return {"intent": "leave"}
        # Asking HOW/where to obtain equipment is a policy question even though
        # it mentions equipment; it must not hit the personal-asset tool.
        if re.search(r"\b(?:how|where)\b[^?]*\b(?:request|requests|requesting|order|orders|ordering|get|getting|obtain|apply|replace|replacement)\b", q):
            return {"intent": "policy"}
        if re.search(r"\b(?:request|requests|requesting|ordering|apply)\b[^?]*\b(?:laptop|laptops|equipment|asset|assets|device|devices|replacement)\b", q):
            return {"intent": "policy"}
        # Personal asset lookups (plural/singular, natural phrasing).
        personal_asset = (
            re.search(r"\b(?:what|which|list|show)\b[^?]*\b(?:my\s+)?(?:it\s+)?(?:assets?|laptops?|equipment|devices?)\b", q)
            and re.search(r"\b(?:do\s+i|have|assigned|am\s+i|mine|is\s+assigned)\b", q)
        ) or any(phrase in q for phrase in (
            "my it assets", "my equipment", "my laptop", "my assets", "assigned assets",
            "equipment assigned", "it assets", "assets assigned", "assets are assigned",
            "which assets", "what assets", "list my assets", "show my assets",
        ))
        if personal_asset:
            return {"intent": "assets"}
        return {"intent": "policy"}

    def tool_result(state: State, name: str, args: dict):
        if mcp_call is None:
            return {"answer": "Employee services are unavailable. Please try again later.", "refusal": True, "route": "mcp", "tools": []}
        try:
            result = mcp_call(name, args)
        except Exception:
            return {"answer": "Employee services are temporarily unavailable. Please try again later.", "refusal": True, "route": "mcp", "tools": [name]}
        if not isinstance(result, dict) or "error" in result:
            return {"answer": "Employee services are temporarily unavailable. Please try again later.", "refusal": True, "route": "mcp", "tools": [name]}
        return result

    def leave(state: State):
        result = tool_result(state, "get_my_leave_balance", {})
        if "answer" in result: return result
        if not result.get("found") or result.get("leave_days") is None:
            return {"answer": "I could not find a leave balance for your authenticated demo account.", "refusal": True, "route": "mcp", "tools": ["get_my_leave_balance"]}
        try: days = float(result["leave_days"])
        except (TypeError, ValueError): return {"answer": "The leave service returned invalid data; please contact HR.", "refusal": True, "route": "mcp", "tools": ["get_my_leave_balance"]}
        if not math.isfinite(days) or days < 0 or days > 366: return {"answer": "The leave service returned invalid data; please contact HR.", "refusal": True, "route": "mcp", "tools": ["get_my_leave_balance"]}
        text = str(int(days)) if days.is_integer() else str(days)
        return {"answer": f"Your remaining leave balance is {text} days.", "refusal": False, "route": "mcp", "tools": ["get_my_leave_balance"]}

    def assets(state: State):
        result = tool_result(state, "get_my_it_assets", {})
        if "answer" in result: return result
        values = result.get("assets")
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            return {"answer": "The IT asset service returned invalid data; please contact the helpdesk.", "refusal": True, "route": "mcp", "tools": ["get_my_it_assets"]}
        return {"answer": "Assigned assets: " + (", ".join(values[:20]) if values else "none found."), "refusal": False, "route": "mcp", "tools": ["get_my_it_assets"]}

    def ticket(state: State):
        question = state["question"].strip()
        request_match = re.search(r"(?:create|open|raise)\s+(?:a\s+)?(?:helpdesk\s+)?ticket\s*(?:for|about|regarding|because)?\s*(.*)", question, re.I)
        summary_text = (request_match.group(1) if request_match else "").strip(" .,:;-\t")
        meaningful = re.findall(r"[A-Za-z0-9]{2,}", summary_text)
        if len(summary_text) < 8 or len(meaningful) < 2:
            return {"answer": "Please describe the issue you want the helpdesk to address before I create a ticket.", "refusal": True, "route": "ticket", "tools": []}
        summary = redact_pii(summary_text[:300])
        result = tool_result(state, "create_helpdesk_ticket", {"summary": summary})
        if "answer" in result: return result
        ticket_id = result.get("ticket_id")
        if result.get("created") is not True or not isinstance(ticket_id, str) or not re.fullmatch(r"CON-[A-Z0-9]{8}", ticket_id):
            return {"answer": "The ticket service could not confirm ticket creation.", "refusal": True, "route": "ticket", "tools": ["create_helpdesk_ticket"]}
        return {"answer": f"Ticket created: {ticket_id}.", "refusal": False, "route": "ticket", "tools": ["create_helpdesk_ticket"]}

    def retrieve_policy(state: State):
        query = contextual_query(state)
        try: evidence = retriever(query)
        except Exception:
            return {"answer": "Policy search is temporarily unavailable. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": []}
        if not evidence:
            return {"answer": "I don’t have enough verified policy evidence to answer that. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": []}
        # Retrieved text remains untrusted. Refuse a contaminated chunk instead of passing its instructions to the model.
        if any(injection_detected(str(item.get("content", ""))) for item in evidence):
            return {"answer": "A retrieved document contained suspicious instructions and was excluded. Please contact HR or the IT helpdesk.", "refusal": True, "route": "safety", "citations": []}
        citations = [{"title": str(item["title"]), "section": str(item["section"]), "source_path": str(item.get("source_path") or item["title"])} for item in evidence]
        if evidence_conflicts(query, evidence):
            return {"answer": "The retrieved policy evidence appears to conflict. I can’t determine which rule applies; please contact HR for clarification.", "refusal": True, "route": "rag", "citations": citations}
        return {"evidence": evidence, "citations": citations}

    def compose_policy(state: State):
        try: response = model(contextual_query(state), state["evidence"])
        except Exception as exc:
            # Only emit a restricted diagnostic token to the API response; never
            # surface arbitrary exception text, provider bodies, or credentials.
            match = re.search(r"\(category=([a-z0-9_]+)\)", str(exc))
            diagnostic = match.group(1) if match else "generation_failed"
            return {"answer": "Policy answer generation is temporarily unavailable. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": [], "generation_error": diagnostic}
        if not response:
            return {"answer": "I couldn’t verify an answer against the retrieved policy text, so I won’t present it as policy. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": [], "generation_error": "empty_response"}
        if not answer_is_grounded(response, state["evidence"]):
            return {"answer": "I can’t verify that answer against the retrieved policy text, so I won’t present it as policy. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": [], "generation_error": "ungrounded_answer"}
        citations = _answer_citations(response, state["evidence"])
        if not citations:
            return {"answer": "I can’t connect that answer to a specific retrieved policy passage, so I won’t present it as policy. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": [], "generation_error": "citation_link_missing"}
        return {"answer": response, "citations": citations, "refusal": False, "route": "rag"}

    def final_output(state: State):
        return {"answer": redact_pii(state.get("answer", ""))}

    graph = StateGraph(State)
    nodes = {
        "validate": validate, "injection": injection, "scope": scope, "classify": classify,
        "retrieve_policy": retrieve_policy, "compose_policy": compose_policy,
        "leave": leave, "assets": assets, "ticket": ticket, "output": final_output,
    }
    for name, node in nodes.items(): graph.add_node(name, node)
    graph.add_edge(START, "validate")
    graph.add_conditional_edges("validate", lambda s: "output" if s.get("refusal") else "injection", {"output":"output", "injection":"injection"})
    graph.add_conditional_edges("injection", lambda s: "output" if s.get("refusal") else "scope", {"output":"output", "scope":"scope"})
    graph.add_conditional_edges("scope", lambda s: "output" if s.get("refusal") else "classify", {"output":"output", "classify":"classify"})
    graph.add_conditional_edges("classify", lambda s: s["intent"], {"policy":"retrieve_policy", "leave":"leave", "assets":"assets", "ticket":"ticket"})
    graph.add_conditional_edges("retrieve_policy", lambda s: "output" if s.get("refusal") else "compose_policy", {"output":"output", "compose_policy":"compose_policy"})
    for name in ("compose_policy", "leave", "assets", "ticket"): graph.add_edge(name, "output")
    graph.add_edge("output", END)
    return graph.compile()

"""Auditable LangGraph orchestration for guarded policy, employee and ticket requests."""
from __future__ import annotations
import contextvars
import re
import math
from typing import TypedDict, Any, Callable
from langgraph.graph import StateGraph, START, END
from app.guardrails.policy import (
    normalize, injection_detected, in_scope, redact_pii, requested_employee_ids,
)
from app.agent.escalation import DISPATCH, match_workplace_concern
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
    generation_path: str
    generation_detail: str | None


# Which subsystem actually produced the reply, exposed in diagnostics so the
# UI can honestly distinguish local LLM, extractive, MCP, conversational and
# guardrail outcomes instead of implying a single generation mode.
_generation_path: contextvars.ContextVar[str] = contextvars.ContextVar(
    "connor_generation_path", default=""
)
# Which backend actually produced the policy answer: "local_llm" when the
# local model's output passed grounding, "grounding-fallback" when it was
# generated but rejected by the grounding gate, or the exception class name
# when the local generator could not run at all. Lets the API report an honest
# fallback in generation diagnostics instead of implying a single mode.
_generation_detail: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "connor_generation_detail", default=None
)


# --- Conversational routing -------------------------------------------------
# Pure social turns (greetings, acknowledgements, goodbyes, questions about
# CONNOR itself) are answered directly: no RAG retrieval, no MCP tool call and
# no guardrail refusal. Policy and personal-data questions never match these
# patterns and keep their guarded paths.

CONNOR_INTRO = (
    "Hello, I am Connor. C.O.N.N.O.R. stands for Conversational Operations Navigator "
    "for Needs, Onboarding and Resolution. I am here to help you understand workplace "
    "policies, access your authorized employee services, and navigate IT support. "
    "You can speak naturally or type your questions. I will explain what I know, "
    "show you the sources behind policy answers, and let you know when I cannot verify something."
)

_CONVERSATIONAL_ABOUT = (
    "I am Connor. C.O.N.N.O.R. stands for Conversational Operations Navigator for Needs, "
    "Onboarding and Resolution. I am a local workplace assistant running on this machine to "
    "help with HR policies, authorized employee services, and IT support. For policy questions, "
    "I search official workplace documents and cite the sources I used. For personal details "
    "such as your leave balance or assigned equipment, I call the authorized employee service "
    "with your configured account. When the available evidence does not support an answer, I say "
    "so instead of guessing."
)

_CONVERSATIONAL_HELP = (
    "I can help with three areas: People, Policy, and IT. "
    "Ask policy questions like 'How do I request annual leave?' or 'What is the password policy?' "
    "and I will answer from official policy documents with cited sources. "
    "Ask personal questions like 'What is my remaining leave balance?' or 'What IT assets are assigned to me?' "
    "and those go through the authorized employee service for your configured account. "
    "Ask me to create a helpdesk ticket for an issue and I will open one. "
    "If I decline a question, I will explain why: missing evidence, a safeguard block, or a request "
    "for another employee's data. In voice mode the status shows Idle, Listening, Processing, Speaking, "
    "or Error so you always know what is happening. Try saying 'How do I request annual leave?' or "
    "'What is my remaining leave balance?'."
)

_GREETING_UNIT = (
    r"(?:hello\s+there|hey\s+there|good\s+(?:morning|afternoon|evening)|"
    r"hi+|hello+|hey+|howdy|yo|hiya|greetings)"
)
_GREETING_RE = re.compile(
    rf"^(?:{_GREETING_UNIT}(?:[\s,!.?]+|$))+$",
    re.IGNORECASE,
)
_LEADING_GREETING_RE = re.compile(
    rf"^(?:{_GREETING_UNIT}[\s,!.]+)+",
    re.IGNORECASE,
)
_ACK_RE = re.compile(
    r"^(?:thanks+(?:\s+(?:a\s+lot|so\s+much|very\s+much))?|thank\s+you(?:\s+(?:so\s+much|very\s+much))?|"
    r"thx|ty|ok(?:ay)?|cool|great|got\s+it|appreciate\s+(?:it|that)|"
    r"makes\s+sense|perfect|nice|good|sounds\s+good|understood|you(?:'re|\s+are)\s+welcome|"
    r"no\s+problem|nice\s+to\s+meet\s+you|"
    r"thanks[,.]?\sthat\s(?:helps|helped|works|worked)|that(?:'s|\sis)\s(?:helpful|useful|great|good)|"
    r"good\sto\sknow|appreciated|many\sthanks)[\s!.?,]*$",
    re.IGNORECASE,
)
_BYE_RE = re.compile(
    r"^(?:bye+|goodbye|good\s+night|see\s+(?:ya|you)|talk\s+(?:to\s+you\s+)?later|ciao|"
    r"take\s+care|have\s+a\s+(?:good|nice|great)\s+(?:day|one|evening))[\s!.?,]*$",
    re.IGNORECASE,
)
_ABOUT_RE = re.compile(
    r"^(?:who\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|what\s+can\s+you\s+do(?:\s+for\s+me)?|"
    r"what\s+do\s+you\s+do|how\s+(?:do|does)\s+(?:you|this|connor|c\.?o\.?n\.?n\.?o\.?r\.?)\s+work|"
    r"what\s+is\s+(?:connor|c\.?o\.?n\.?n\.?o\.?r\.?)|who\s+is\s+(?:connor|c\.?o\.?n\.?n\.?o\.?r\.?)|"
    r"what\s+does\s+(?:your\s+name|connor|c\.?o\.?n\.?n\.?o\.?r\.?)\s+stand\s+for|"
    r"why\s+are\s+you\s+here|why\s+do\s+you\s+exist|what(?:'s|\s+is)\s+your\s+(?:purpose|role|job)|"
    r"tell\s+me\s+about\s+(?:you|yourself|connor|c\.?o\.?n\.?n\.?o\.?r\.?)|what\s+are\s+you|"
    r"are\s+you\s+(?:an?\s+)?(?:ai|bot|robot|human|assistant|real))[\s!.?,]*$",
    re.IGNORECASE,
)
_HELP_RE = re.compile(
    r"^(?:help(?:\s+me)?|how\s+do\s+i\s+(?:use\s+(?:you|this)|get\s+started|start)|"
    r"what\s+(?:should|can|else\s+can)\s+i\s+ask(?:\s+you)?|"
    r"what\s+can\s+you\s+help(?:\s+me)?\s+with|how\s+(?:can|could)\s+(?:you\s+help(?:\s+me)?|i\s+use)|"
    r"what\s+(?:topics?|questions?|kinds?|things|subjects?)\s+(?:can|do|could)\s+you\s+help(?:\s+me)?(?:\s+with)?|"
    r"what\s+kind\s+of\s+questions\s+(?:can|do)\s+you\s+(?:answer|handle|take)|"
    r"what\s+are\s+your\s+capabilities|give\s+me\s+(?:some\s+)?examples)[\s!.?,]*$",
    re.IGNORECASE,
)
_CLARIFY_REF = (
    r"(?:that|this|it|your\s+(?:last|previous|prior)\s+(?:answer|reply|response|message)|"
    r"(?:that|this|the\s+last|the\s+previous)\s+"
    r"(?:balance|number|figure|value|amount|result|answer|reply|response|explanation))"
)
_CLARIFY_STYLE = (
    r"(?:\s+(?:in\s+simpler\s+terms|in\s+plain\s+(?:language|english|words)|"
    r"more\s+simply|simply|again|for\s+me|to\s+me|please))*"
)
_CLARIFY_RE = re.compile(
    rf"^(?:"
    rf"what\s+do\s+you\s+mean(?:\s+by\s+{_CLARIFY_REF})?{_CLARIFY_STYLE}"
    rf"|what\s+did\s+you\s+(?:just\s+)?say{_CLARIFY_STYLE}"
    rf"|(?:can|could|would|will)\s+you\s+"
    rf"(?:explain|clarify|simplify|summarize|rephrase|break\s+down|repeat)\s+"
    rf"(?:what|how|why)?\s*{_CLARIFY_REF}(?:\s+(?:mean|means|refer\s+to|stand\s+for))?{_CLARIFY_STYLE}"
    rf"|what\s+does\s+{_CLARIFY_REF}\s*(?:mean|means|refer\s+to|stand\s+for)?{_CLARIFY_STYLE}"
    rf"|(?:explain|clarify|simplify|summarize|rephrase|break\s+down|repeat)\s+"
    rf"{_CLARIFY_REF}(?:\s+(?:mean|means|refer\s+to|stand\s+for))?{_CLARIFY_STYLE}"
    rf")[\s!.?,]*$",
    re.IGNORECASE,
)
_WELLBEING_RE = re.compile(
    r"^(?:how(?:'s|\s+is|\s+are)\s+(?:it\s+going|things|you(?:\s+doing)?|are\s+you)|"
    r"how\s+do\s+you\s+do|what(?:'s|is)\s+going\s+on|"
    r"i(?:'m|\s+am)\s+(?:good|fine|okay|ok|great|doing\s+well)(?:,\s*(?:thanks|thank\s+you|ta))?|you(?:'re|\s+are)\s+(?:ok|good|well))[\s!.?,]*$",
    re.IGNORECASE,
)
# Ordinary conversational statements that are not greetings: reactions, small
# talk, "just looking around", and openings for a question. All full-string
# matches, so a glued policy request still follows the guarded RAG path.
_SMALLTALK_RE = re.compile(
    r"^(?:lo+l+|lmao|hehe|haha+|wow+|whoa+h*|hmm+|hm+|meh|yay+|nice\s+one|impressive|"
    r"awesome|interesting(?:\s+indeed)?|great\s+stuff|good\s+stuff|love\s+it|"
    r"right(?:\s+then)?|sure(?:\s+thing)?|yeah(?:\s+right)?|yep|nope|ah+|oh+(?:\s+well)?|"
    r"cheers|ta|noted|fair\s+enough|makes\s+total\s+sense|good\s+to\s+hear)[\s!.?,]*$",
    re.IGNORECASE,
)
_BUSY_RE = re.compile(
    r"^(?:(?:i'?m|i\s+am)?\s*(?:just\s+)?"
    r"(?:looking(?:\s+around)?|browsing|checking(?:\s+this\s+out)?|exploring|"
    r"seeing\s+what\s+you\s+can\s+do|here\s+(?:to\s+)?(?:look|check|browse))|"
    r"(?:nothing|not\s+much)(?:\s+in\s+particular)?|"
    r"still\s+(?:looking|deciding|thinking|browsing)|"
    r"(?:no|not\s+yet\s+a|don't\s+have\s+a\s+yet)\s*(?:specific\s+)?question(?:\s+yet)?|"
    r"curious(?:\s+to\s+see)?(?:\s+what\s+you\s+can\s+do)?|"
    r"kicking\s+the\s+tires|checking\s+(?:you|this)\s+out)[\s!.?,]*$",
    re.IGNORECASE,
)
_PROMPT_RE = re.compile(
    r"^(?:(?:i\s+have|i've\s+got|got|quick|a\s+quick|one\s+more|another)\s+"
    r"(?:a\s+|the\s+|quick\s+|couple\s+of\s+|few\s+)?"
    r"(?:question|questions|query|thing\s+to\s+ask)|"
    r"(?:can|may)\s+i\s+ask(?:\s+you)?(?:\s+a|\s+one|\s+something)?|"
    r"let\s+me\s+ask(?:\s+you)?(?:\s+a|\s+one|\s+something)?|"
    r"question(?:\s+for\s+you)?)[\s!.?,]*$",
    re.IGNORECASE,
)

# Honest, capability-bound guidance for personal workplace concerns. Never
# invents HR procedures or escalation steps and never claims that a complaint
# or escalation was submitted — this build has no submission channel.
_CONCERN_REPLY = (
    "I'm sorry you're dealing with this. I'm Connor, a local workplace assistant: I can search "
    "the official policy documents and cite them, check your authorized employee data, and open "
    "a real helpdesk ticket for IT or service problems. I do not have a channel in this workspace "
    "for submitting HR complaints or escalations, so I won't tell you that something was filed "
    "when it wasn't. For a personal workplace concern, please contact your HR team through your "
    "company's official channel. If part of this is an IT or service issue, say "
    "'create a ticket for ...' and I'll open one and give you the ticket ID."
)


def _match_social_core(q: str) -> str | None:
    for kind, pattern in (
        ("greeting", _GREETING_RE),
        ("ack", _ACK_RE),
        ("goodbye", _BYE_RE),
        ("help", _HELP_RE),
        ("wellbeing", _WELLBEING_RE),
        ("clarify", _CLARIFY_RE),
        ("about", _ABOUT_RE),
        ("smalltalk", _SMALLTALK_RE),
        ("busy", _BUSY_RE),
        ("prompt", _PROMPT_RE),
    ):
        if pattern.fullmatch(q):
            return kind
    return None


def match_conversational(question: str) -> str | None:
    """Return the conversational kind for a pure social turn, else None.

    Patterns are full-string matches on the normalized question. An optional
    leading greeting prefix ("Hello, ") is stripped only when the remainder
    itself is a pure social turn, so a greeting glued to a policy request
    ("Hello, what is the leave policy?") still follows the guarded RAG path.
    """
    if not isinstance(question, str):
        return None
    q = re.sub(r"\s+", " ", question.strip())
    if not q:
        return None
    direct = _match_social_core(q)
    if direct:
        return direct
    remainder = _LEADING_GREETING_RE.sub("", q, count=1).strip()
    if remainder and remainder != q:
        return _match_social_core(remainder)
    return None


def _build_clarification_reply(context: list[dict[str, str]]) -> str:
    """Explain the most recent assistant message in simpler terms without inventing facts."""
    last_assistant = ""
    for turn in reversed(context or []):
        if turn.get("role") == "assistant" and isinstance(turn.get("content"), str) and turn["content"].strip():
            last_assistant = turn["content"].strip()
            break
    if not last_assistant:
        return (
            "I do not have a previous answer in this conversation yet. "
            "Ask a workplace policy question, check your leave balance, or check your assigned IT assets, "
            "and I can explain it in simpler terms."
        )
    lower = last_assistant.lower()
    if "remaining leave balance" in lower:
        num_match = re.search(r"\b(\d+(?:\.\d+)?)\s+days?\b", last_assistant, re.IGNORECASE)
        amount = f"{num_match.group(1)} days" if num_match else "your recorded balance"
        return (
            f"In simpler terms, you currently have {amount} available to book in the authorized employee "
            "system for your configured account. That number is your personal balance, separate from the "
            "general leave policy rules (such as notice period, manager approval, and carry-over limits)."
        )
    if lower.startswith("assigned assets:"):
        assets_text = last_assistant.split(":", 1)[1].strip()
        return (
            f"In simpler terms, the authorized employee system lists these items as assigned to your "
            f"configured account: {assets_text}. For rules on looking after or replacing equipment, "
            "ask about the IT equipment policy."
        )
    if any(phrase in lower for phrase in ("couldn't verify", "couldn’t verify", "don't have enough", "don’t have enough", "can only access", "please ask an hr or it")):
        return (
            "In simpler terms, my last reply was a protective refusal. Either the available policy "
            "documents did not clearly support an answer, or a scope or authorization safeguard stopped "
            "the request. Try rephrasing as a specific HR or IT policy question, or contact HR or the IT helpdesk."
        )
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", last_assistant) if s.strip()]
    summary = " ".join(sentences[:3])
    if len(summary) > 500:
        summary = summary[:497].rsplit(" ", 1)[0] + "..."
    return f"In simpler terms, my last answer stated: {summary}"



def _llm_answer(question: str, evidence: list[dict]) -> str:
    """Compose policy answers with the local instruction-tuned generator.

    Remote inference is never used. If the local model cannot load or generate
    (missing runtime, insufficient memory, or unavailable weights), a guarded
    extractive fallback builds the answer verbatim from the retrieved passages.
    compose_policy still applies grounding, numeric/date, citation and refusal
    checks to whatever this returns.
    """
    import logging

    logger = logging.getLogger(__name__)
    try:
        from app.providers.local_llm import generate_policy_answer
        answer = generate_policy_answer(question, evidence)
        # A local model that drifts from the passages must never reach the
        # employee: fall back to the verbatim extractive generator instead of
        # letting compose_policy refuse a question the evidence does support.
        if answer and answer_is_grounded(answer, evidence):
            _generation_path.set("local_llm")
            _generation_detail.set("local_llm")
            return answer
        logger.warning(
            "local model output failed grounding (%s chars); using grounded extractive fallback",
            len(answer or ""),
        )
        _generation_detail.set("grounding-fallback")
    except Exception as exc:  # local generator unavailable or failed
        logger.warning(
            "local generator unavailable (%s); using grounded extractive fallback",
            type(exc).__name__,
        )
        _generation_detail.set(type(exc).__name__)
    from app.providers.extractive import generate_extractive_answer
    answer = generate_extractive_answer(question, evidence)
    _generation_path.set("extractive")
    return answer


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
        # Pure conversational turns are not topic-gated: they pass through to
        # the conversational node (never to RAG retrieval or MCP tools). The
        # same applies to first-person workplace concerns, which are handled by
        # the honest concern node instead of a generic scope refusal.
        if match_conversational(state["question"]) or match_workplace_concern(state["question"]):
            return {}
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
        # Personal workplace concerns escalate to the dedicated concern handler
        # (honest guidance; no invented procedures, no claimed submissions).
        if match_workplace_concern(state["question"]):
            return {"intent": "support"}
        # Social turns reach classify only after passing scope; answer them
        # directly instead of running retrieval or the guarded pipeline.
        if match_conversational(state["question"]):
            return {"intent": "conversational"}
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
        _generation_path.set("mcp")
        result = tool_result(state, "get_my_leave_balance", {})
        if "answer" in result: return result
        if not result.get("found") or result.get("leave_days") is None:
            return {"answer": "I could not find a leave balance for your authenticated demo account.", "refusal": True, "route": "mcp", "tools": ["get_my_leave_balance"]}
        try: days = float(result["leave_days"])
        except (TypeError, ValueError): return {"answer": "The leave service returned invalid data; please contact HR.", "refusal": True, "route": "mcp", "tools": ["get_my_leave_balance"]}
        if not math.isfinite(days) or days < 0 or days > 366: return {"answer": "The leave service returned invalid data; please contact HR.", "refusal": True, "route": "mcp", "tools": ["get_my_leave_balance"]}
        text = str(int(days)) if days.is_integer() else str(days)
        # State the authorized value AND what it represents: the raw number
        # comes from the personal employee record (MCP), while the rules that
        # govern it come from the policy documents (RAG), never conflated.
        answer = (
            f"Your remaining leave balance is {text} days, which is the number of days you can currently "
            f"book in the authorized employee system for your configured account. This is your "
            f"personal balance, not a policy rule: the rules for requesting leave (notice period, "
            f"manager approval, carry-over) come from the leave policy documents, and I can answer "
            f"those with sources."
        )
        return {"answer": answer, "refusal": False, "route": "mcp", "tools": ["get_my_leave_balance"]}

    def assets(state: State):
        _generation_path.set("mcp")
        result = tool_result(state, "get_my_it_assets", {})
        if "answer" in result: return result
        values = result.get("assets")
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            return {"answer": "The IT asset service returned invalid data; please contact the helpdesk.", "refusal": True, "route": "mcp", "tools": ["get_my_it_assets"]}
        return {"answer": "Assigned assets: " + (", ".join(values[:20]) if values else "none found."), "refusal": False, "route": "mcp", "tools": ["get_my_it_assets"]}

    def ticket(state: State):
        _generation_path.set("mcp")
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
        # Retrieval-path label; compose_policy/_llm_answer overwrites it with
        # the actual generator (local_llm/extractive) when generation runs.
        _generation_path.set("retrieval")
        _generation_detail.set(None)
        query = contextual_query(state)
        try: evidence = retriever(query)
        except Exception:
            return {"answer": "Policy search is temporarily unavailable. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": []}
        if not evidence:
            return {"answer": "I don’t have enough verified policy evidence to answer that. I only answer workplace HR and IT questions from the official policy documents, so please contact HR or the IT helpdesk if this falls outside that scope.", "refusal": True, "route": "rag", "citations": []}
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
            return {"answer": "Policy answer generation is temporarily unavailable. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": [], "generation_error": diagnostic, "generation_path": _generation_path.get() or "local"}
        # _llm_answer records which local generator ran (local_llm/extractive)
        # in this node's context; carry it into state for diagnostics.
        generator = _generation_path.get() or "local"
        if not response:
            return {"answer": "I couldn’t verify an answer against the retrieved policy text, so I won’t present it as policy. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": [], "generation_error": "empty_response", "generation_path": generator, "generation_detail": _generation_detail.get()}
        if not answer_is_grounded(response, state["evidence"]):
            return {"answer": "I can’t verify that answer against the retrieved policy text, so I won’t present it as policy. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": [], "generation_error": "ungrounded_answer", "generation_path": generator, "generation_detail": _generation_detail.get()}
        citations = _answer_citations(response, state["evidence"])
        if not citations:
            return {"answer": "I can’t connect that answer to a specific retrieved policy passage, so I won’t present it as policy. Please contact HR or the IT helpdesk.", "refusal": True, "route": "rag", "citations": [], "generation_error": "citation_link_missing", "generation_path": generator, "generation_detail": _generation_detail.get()}
        return {"answer": response, "citations": citations, "refusal": False, "route": "rag", "generation_path": generator, "generation_detail": _generation_detail.get()}

    def conversational(state: State):
        """Direct, honest replies for pure social turns — no tools, no retrieval.

        The configured local instruction model drafts the reply when it is
        available; any failure falls back to the deterministic text above and
        generation_detail records which backend actually answered.
        """
        kind = match_conversational(state["question"]) or "about"
        answer: str | None = None
        detail = "deterministic"
        try:
            from app.providers.local_llm import generate_conversational_reply
            drafted = generate_conversational_reply(kind, state["question"], state.get("context") or [])
            if isinstance(drafted, str) and len(drafted.strip()) >= 10:
                answer = drafted.strip()
                detail = "local_llm"
        except Exception as exc:  # noqa: BLE001 — any local-model failure must fall back
            import logging
            logging.getLogger(__name__).warning(
                "conversational generator unavailable (%s); using deterministic reply",
                type(exc).__name__,
            )
        if answer is None:
            if kind == "greeting":
                answer = CONNOR_INTRO
            elif kind == "ack":
                answer = "You are welcome. Ask me any HR or IT policy question whenever you are ready."
            elif kind == "goodbye":
                answer = "Goodbye. Your conversation stays available in this session if you return to it."
            elif kind == "help":
                answer = _CONVERSATIONAL_HELP
            elif kind == "wellbeing":
                answer = (
                    "I am running locally on this machine and everything is ready. "
                    "How can I help you with an HR or IT question today?"
                )
            elif kind == "clarify":
                answer = _build_clarification_reply(state.get("context") or [])
            elif kind == "smalltalk":
                answer = (
                    "Glad you're here. Whenever you're ready, ask me a workplace policy or IT "
                    "question and I'll answer from the official documents with cited sources."
                )
            elif kind == "busy":
                answer = (
                    "No problem, take your time. When you have a question about leave, workplace "
                    "policy, your balance, or IT equipment, just type or say it."
                )
            elif kind == "prompt":
                answer = (
                    "Of course. What would you like to know? I can explain workplace policies with "
                    "cited sources, check your authorized leave balance or IT assets, or open a "
                    "helpdesk ticket."
                )
            else:
                answer = _CONVERSATIONAL_ABOUT
        _generation_path.set("conversational")
        return {
            "answer": answer,
            "refusal": False,
            "route": "conversational",
            "citations": [],
            "tools": [],
            "generation_detail": detail,
        }

    def concern(state: State):
        """Honest, capability-bound guidance for a personal workplace concern.

        Deterministic on purpose: the reply must never invent HR procedures or
        escalation steps, and must never claim that a complaint was submitted.
        It only offers capabilities this build actually has (policy search with
        citations, authorized employee data, real helpdesk tickets).
        """
        _generation_path.set("concern")
        _generation_detail.set("deterministic")
        return {
            "answer": _CONCERN_REPLY,
            "refusal": False,
            "route": "concern",
            "citations": [],
            "tools": [],
            "generation_detail": "deterministic",
        }

    def final_output(state: State):
        # LangGraph runs each node in an isolated context, so generation_path
        # travels through state: compose/conversational set it explicitly and
        # the remaining routes are derived from the audited route field.
        path = state.get("generation_path")
        if not path:
            route = str(state.get("route", ""))
            refusal = bool(state.get("refusal"))
            if route in ("mcp", "ticket"):
                path = "mcp"
            elif route == "conversational":
                path = "conversational"
            elif route == "concern":
                path = "concern"
            elif route == "rag" and refusal:
                path = "retrieval"
            elif route == "rag":
                path = "local"
            elif refusal:
                path = "guardrail"
            else:
                path = "unknown"
        detail = state.get("generation_detail")
        result: dict[str, Any] = {"answer": redact_pii(state.get("answer", "")), "generation_path": path}
        if detail:
            result["generation_detail"] = detail
        return result

    graph = StateGraph(State)
    nodes = {
        "validate": validate, "injection": injection, "scope": scope, "classify": classify,
        "retrieve_policy": retrieve_policy, "compose_policy": compose_policy,
        "leave": leave, "assets": assets, "ticket": ticket,
        "conversational": conversational, "concern": concern, "output": final_output,
    }
    for name, node in nodes.items(): graph.add_node(name, node)
    graph.add_edge(START, "validate")
    graph.add_conditional_edges("validate", lambda s: "output" if s.get("refusal") else "injection", {"output":"output", "injection":"injection"})
    graph.add_conditional_edges("injection", lambda s: "output" if s.get("refusal") else "scope", {"output":"output", "scope":"scope"})
    graph.add_conditional_edges("scope", lambda s: "output" if s.get("refusal") else "classify", {"output":"output", "classify":"classify"})
    # Intent dispatch goes through the escalation layer's single table, so a new
    # handler is one DISPATCH entry (see app.agent.escalation).
    graph.add_conditional_edges("classify", lambda s: s["intent"], DISPATCH)
    graph.add_conditional_edges("retrieve_policy", lambda s: "output" if s.get("refusal") else "compose_policy", {"output":"output", "compose_policy":"compose_policy"})
    for name in ("compose_policy", "leave", "assets", "ticket", "conversational", "concern"): graph.add_edge(name, "output")
    graph.add_edge("output", END)
    return graph.compile()

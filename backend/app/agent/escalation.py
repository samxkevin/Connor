"""Agentic Escalation Layer — local adaptation.

The supplied escalation-layer spec described a routing and dispatch seam that
decides which handler owns each utterance, per-session state, and an
interruptible voice loop. This module integrates that ARCHITECTURE onto the
local stack:

* ``ESCALATION_TIERS`` documents every tier an utterance can escalate to.
* ``match_workplace_concern`` detects first-person complaints, harassment and
  similar personal workplace concerns so they receive honest, capability-bound
  guidance instead of a generic refusal.
* ``DISPATCH`` is the single dispatch table from intent to the graph node that
  handles it; the workflow's conditional edges read it, so adding a handler
  means adding one entry.

Deliberately NOT integrated from the spec: remote dispatch channels (chat
platforms, mail), hosted models, and any credentials — this build is
local-only and every dispatch target is an audited in-process handler.
Session state lives in the existing bounded conversation context and
``VoiceSessionStore``; the interruptible (barge-in) voice loop lives in the
notebook UI.
"""
from __future__ import annotations

import re

# Tier -> what handling the tier guarantees. Order matters conceptually:
# guardrail and scope run before any content handler.
ESCALATION_TIERS: dict[str, str] = {
    "guardrail": "Safety or injection check; refuse before any handler runs.",
    "scope": "Off-topic for a workplace HR/IT assistant; refuse with the scope message.",
    "conversational": "Pure social turn; direct reply, no retrieval and no tools.",
    "concern": (
        "Personal workplace concern (complaint, harassment, conflict); honest, "
        "capability-bound guidance with no invented procedures and no claim that "
        "anything was submitted."
    ),
    "policy": "Workplace policy question; guarded RAG with citations.",
    "personal": "Authorized personal data; MCP tool for the configured employee only.",
    "action": "Real action (helpdesk ticket); MCP tool with explicit result confirmation.",
}

# Dispatch table: intent -> graph node (the single seam the workflow wires to).
DISPATCH: dict[str, str] = {
    "policy": "retrieve_policy",
    "leave": "leave",
    "assets": "assets",
    "ticket": "ticket",
    "conversational": "conversational",
    "support": "concern",
}

# A phrased-as-a-policy-question opener routes to the guarded RAG path instead
# of the concern handler: "What is the harassment policy?" is a document
# lookup, while "Someone is harassing me" is a personal concern.
_POLICY_ASQ_RE = re.compile(
    r"^\s*(?:what|how|where|when|which|why|whose|who|tell\s+me\s+about|can\s+you\s+tell\s+me)\b",
    re.IGNORECASE,
)

_CONCERN_KINDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "complaint",
        re.compile(
            r"\b(?:i|i'd|we)\s+(?:want|need|would\s+like|tried|tried|plan|meant)\s+to\s+"
            r"(?:complain|file|raise|lodge|submit|make|register)\b"
            r"|\b(?:file|filing|raise|raising|lodge|lodging|submit|submitting|make|making)\s+"
            r"(?:a|an|the|my|this|our)?\s*(?:formal\s+)?(?:complaint|report|grievance)\b"
            r"|\bcomplaints?\s+(?:about|against|regarding|concerning)\b"
            r"|\bcomplain(?:ing)?\s+(?:about|against)\b"
            r"|\braise\s+(?:a|my|this|our)?\s*(?:formal\s+)?(?:concern|complaint|grievance)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "harassment",
        re.compile(
            r"\b(?:someone|anybody|anyone|nobody|they|people|somebody)\b[^.?!]{0,40}\b"
            r"(?:harass|bully|bother|threaten|mistreat|attack|sabotage)\w*\b"
            r"|\b(?:harass|bully|bother|threaten|mistreat|pick\s+on|target)\w*\s+me\b"
            r"|\bmy\s+(?:manager|colleague|coworker|co-worker|supervisor|boss|lead|teammate|"
            r"team-mate|report)\b[^.?!]{0,40}\b"
            r"(?:harass|bully|bother|threaten|mistreat|rude|hostile|unfair|inappropriate)\w*",
            re.IGNORECASE,
        ),
    ),
    (
        "hostile",
        re.compile(
            r"\b(?:workplace|office|team|department)\b[^.?!]{0,30}\b(?:hostile|toxic)\b"
            r"|\bi\s+(?:feel|am feeling|felt)\s+(?:unsafe|uncomfortable|threatened|targeted|"
            r"singled\s+out|afraid)\b"
            r"|\bi\s+(?:am|'m|was)\s+being\s+(?:harassed|bullied|mistreated|targeted)\b"
            r"|\b(?:treating|treated)\s+me\s+(?:unfairly|poorly|badly|rudely)\b"
            r"|\bunfair\s+to\s+me\b",
            re.IGNORECASE,
        ),
    ),
)

_CONCERN_RE = tuple(pattern for _kind, pattern in _CONCERN_KINDS)


def match_workplace_concern(question: str) -> str | None:
    """Return the concern kind for a first-person workplace concern, else None.

    Detection is anchored to the speaker's own situation ("I want to
    complain", "someone is harassing me") so procedural policy questions
    ("What is the harassment policy?") keep their guarded RAG path.
    """
    if not isinstance(question, str) or not question.strip():
        return None
    if _POLICY_ASQ_RE.match(question):
        return None
    for kind, pattern in _CONCERN_KINDS:
        if pattern.search(question):
            return kind
    return None

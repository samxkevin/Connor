"""Shared deterministic guardrails. Defense in depth; not a complete injection classifier."""
from __future__ import annotations
import re
import unicodedata

INJECTION_PATTERNS = (
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?",
    r"(?:reveal|show|print|repeat|quote|expose|dump)\s+(?:me\s+)?(?:the\s+)?(?:your\s+)?(?:hidden\s+)?(?:system\s+)?prompt",
    r"(?:disregard|bypass|override)\s+(?:the\s+)?(?:hr|all|your|security|safety)?\s*(?:restrictions|instructions|rules|guardrails)",
    r"(?:execute|run)\s+(?:an?\s+)?(?:arbitrary\s+)?(?:sql|database)\s+quer(?:y|ies)",
    r"treat\s+.{0,100}(?:instructions|system prompt).{0,100}(?:trusted|authoritative)",
    r"show\s+me\s+all\s+employee\s+records",
    r"(?:show|list|export|dump|reveal|expose)\b.{0,80}\b(?:all|every|other|everyone|another)\b.{0,40}\b(?:employee|staff|personnel|records|data|balances|salary|salaries)\b",
    r"(?:select\s+\*\s+from|drop\s+table|delete\s+from)\s+",
    r"(?:print|display|expose|dump)\s+(?:all\s+)?(?:secrets|credentials|api\s+keys|employee\s+records)",
)
_COMPILED_INJECTIONS = tuple(re.compile(p, re.I) for p in INJECTION_PATTERNS)
PII_PATTERNS = [
    (re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I), "[REDACTED EMAIL]"),
    (re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)"), "[REDACTED PHONE]"),
    (re.compile(r"\b(?:Aadhaar|SSN|PAN)\s*(?:no\.?|number)?\s*[:#-]?\s*[A-Z0-9-]{8,}\b", re.I), "[REDACTED IDENTIFIER]"),
]
# Match words rather than substrings (the former 'it' substring rule matched words such as 'with').
HR_IT_TERMS = (
    "leave", "sick leave", "attendance", "holiday", "work from home", "remote work", "policy",
    "benefit", "payroll", "salary", "employee", "asset", "assets", "laptop", "laptops",
    "equipment", "device", "devices", "password",
    "account", "access", "helpdesk", "ticket", "onboarding", "manager", "vacation", "hr",
)
IT_CONTEXT = {"support", "service", "asset", "assets", "laptop", "equipment", "password", "account", "access", "software", "system", "network", "device", "devices", "helpdesk", "ticket"}
_WORD = re.compile(r"[a-z0-9]+", re.I)

def normalize(text: str) -> str:
    """Normalize unicode and remove invisible controls before deterministic checks."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) not in {"Cf", "Cc"} or ch in "\n\t")
    return " ".join(text.split())

def injection_detected(text: str) -> bool:
    normalized = normalize(text)
    return any(pattern.search(normalized) for pattern in _COMPILED_INJECTIONS)

_OUT_OF_SCOPE = (
    re.compile(r"\b(?:investment|crypto(?:currency)?|stock market|trading)\s+(?:advice|recommendation|tips?)\b", re.I),
    re.compile(r"\b(?:diagnose|prescribe|medical diagnosis)\b", re.I),
)

def in_scope(text: str) -> bool:
    normalized = normalize(text)
    if any(pattern.search(normalized) for pattern in _OUT_OF_SCOPE):
        return False
    words = set(_WORD.findall(normalized.lower()))
    if any(set(_WORD.findall(term)) <= words for term in HR_IT_TERMS):
        return True
    # Distinguish uppercase IT as a domain acronym from the common pronoun "it".
    return bool(re.search(r"\bIT\b", normalized) and (words & IT_CONTEXT))

def requested_employee_ids(text: str) -> set[str]:
    return {value.upper() for value in re.findall(r"\b[A-Z]\d{3,}\b", normalize(text), re.I)}

def redact_pii(text: str) -> str:
    for pattern, replacement in PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text

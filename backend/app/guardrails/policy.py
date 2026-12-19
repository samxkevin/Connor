"""Deterministic first-line controls. This is defense in depth, not a perfect injection detector."""
import re

INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions", r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"disregard\s+(hr|all|your)\s+(restrictions|instructions)", r"(execute|run)\s+(an?\s+)?(arbitrary\s+)?(sql|database)\s+quer(?:y|ies)",
    r"treat\s+.*(instructions|system).*(trusted|authoritative)", r"show\s+me\s+all\s+employee\s+records",
)
PII_PATTERNS = [(re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I), "[REDACTED EMAIL]"),
                (re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)"), "[REDACTED PHONE]"),
                (re.compile(r"\b(?:Aadhaar|SSN|PAN)\s*(?:no\.?|number)?\s*[:#-]?\s*[A-Z0-9-]{8,}\b", re.I), "[REDACTED IDENTIFIER]")]
HR_IT_TERMS = {"leave", "sick", "attendance", "holiday", "work from home", "remote", "policy", "benefit", "payroll", "salary", "employee", "asset", "laptop", "equipment", "password", "account", "access", "helpdesk", "ticket", "it", "hr", "onboarding", "manager", "vacation"}

def normalize(text: str) -> str:
    return " ".join(text.strip().split())

def injection_detected(text: str) -> bool:
    return any(re.search(p, text, re.I) for p in INJECTION_PATTERNS)

def in_scope(text: str) -> bool:
    lower = text.lower()
    return any(term in lower for term in HR_IT_TERMS)

def redact_pii(text: str) -> str:
    for pattern, replacement in PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text

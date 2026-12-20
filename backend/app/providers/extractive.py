"""Guarded local extractive fallback for policy answers.

Used only when the local instruction-tuned generator cannot load or run.
Every emitted sentence is copied verbatim from retrieved evidence, so the
existing grounding, numeric/date and citation gates remain satisfied by
construction. This module performs no network access and never calls a
remote inference provider.
"""
from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_MAX_SENTENCES = 5
_MAX_CHARS = 1000
# Minimum lexical overlap with the question for a chunk to contribute at all.
_MIN_CHUNK_SCORE = 0.15

_STOPWORDS = {
    "about", "after", "also", "been", "being", "between", "from", "have", "into",
    "more", "only", "other", "should", "their", "there", "these", "they", "this",
    "those", "under", "using", "were", "when", "where", "which", "while", "with",
    "would", "your", "must", "than", "then", "that", "them", "will", "what",
    "does", "days", "day", "policy", "employee", "employees",
    # Question framing words that carry no policy meaning.
    "how", "why", "who", "whom", "which", "did", "doing", "done", "please",
    "tell", "give", "much", "many", "kind", "option", "options",
    # Short grammatical words (the tokenizer accepts 3-letter tokens).
    "the", "and", "for", "are", "was", "were", "you", "your", "our", "not",
    "but", "has", "had", "can", "may", "its", "get", "got", "per", "any",
    "all", "out", "own", "too", "now", "yet", "also", "here", "there",
}


def _stem(word: str) -> str:
    for suffix in ("ingly", "edly", "ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _tokens(text: str) -> set[str]:
    return {
        _stem(token)
        for token in re.findall(r"[a-z]{3,}", text.lower())
        if token not in _STOPWORDS and _stem(token) not in _STOPWORDS
    }


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _score(sentence: str, query_tokens: set[str]) -> float:
    """Recall-weighted lexical overlap between a candidate sentence and the question."""
    sentence_tokens = _tokens(sentence)
    if not sentence_tokens or not query_tokens:
        return 0.0
    shared = sentence_tokens & query_tokens
    if not shared:
        return 0.0
    recall = len(shared) / len(query_tokens)
    precision = len(shared) / len(sentence_tokens)
    return 0.75 * recall + 0.25 * precision


def generate_extractive_answer(question: str, evidence: list[dict[str, Any]]) -> str:
    """Compose an answer verbatim from the best-matching retrieved passage.

    The strongest evidence chunk is included in full so procedural answers keep
    their rule, timeline, approval and next-action sentences together. Additional
    chunks contribute only sentences that independently score against the
    question. Returns an empty string when nothing in the evidence relates to
    the question, so the workflow can refuse instead of inventing content.
    """
    query_tokens = _tokens(str(question))
    if not query_tokens:
        return ""
    scored: list[tuple[int, list[str], list[float], float]] = []
    for index, item in enumerate(evidence):
        sentences = _split_sentences(str(item.get("content", "")))
        if not sentences:
            continue
        scores = [_score(sentence, query_tokens) for sentence in sentences]
        scored.append((index, sentences, scores, max(scores)))
    if not scored:
        return ""
    primary_index, primary_sentences, _primary_scores, primary_best = max(
        scored, key=lambda entry: entry[3]
    )
    if primary_best < _MIN_CHUNK_SCORE:
        return ""
    # Coverage guard: the best chunk must speak to a solid share of the
    # question. A chunk that merely mentions one topic word of a multi-part
    # question (e.g. "annual leave" inside a cash-payout-on-resignation
    # question) cannot support an answer, so the workflow refuses instead.
    primary_text = " ".join(primary_sentences)
    shared = _tokens(primary_text) & query_tokens
    required = max(1, -(-4 * len(query_tokens) // 10))  # ceil(0.4 * |q|)
    if len(shared) < required:
        return ""

    selected: dict[tuple[int, int], str] = {}
    for position, sentence in enumerate(primary_sentences):
        selected[(primary_index, position)] = sentence
    for chunk_index, sentences, scores, chunk_best in scored:
        if chunk_index == primary_index or chunk_best < max(0.2, 0.55 * primary_best):
            continue
        for position, (sentence, score) in enumerate(zip(sentences, scores)):
            if score >= max(0.2, 0.55 * primary_best) and len(selected) < _MAX_SENTENCES:
                selected[(chunk_index, position)] = sentence

    ordered = [text for _key, text in sorted(selected.items())][:_MAX_SENTENCES]
    kept: list[str] = []
    for sentence in ordered:
        candidate = " ".join(kept + [sentence])
        if kept and len(candidate) > _MAX_CHARS:
            break
        kept.append(sentence)
    answer = " ".join(kept)
    logger.info(
        "extractive_fallback_used chunks=%d sentences=%d chars=%d",
        len(scored), len(ordered), len(answer),
    )
    return answer

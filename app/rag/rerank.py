"""Deterministic lexical reranker (mock mode).

Score = weighted combination of query content-token coverage in the
chunk, exact phrase presence, and section-title match. A real
cross-encoder reranker can be configured via RERANKER_PROVIDER /
RERANKER_MODEL; mock mode keeps CI deterministic and offline.
"""
from __future__ import annotations

from .normalize import content_tokens, normalize_text, tokenize


def lexical_overlap(query: str, text: str) -> float:
    """Fraction of distinct query content tokens present in text."""
    q = set(content_tokens(query))
    if not q:
        return 0.0
    t = set(tokenize(text))
    return len(q & t) / len(q)


def rerank_score(query: str, chunk_text: str, section_title: str = "") -> float:
    q_tokens = set(content_tokens(query))
    if not q_tokens:
        return 0.0
    chunk_tokens = set(tokenize(chunk_text))
    coverage = len(q_tokens & chunk_tokens) / len(q_tokens)
    section_tokens = set(tokenize(section_title))
    section_match = len(q_tokens & section_tokens) / len(q_tokens)
    phrase_bonus = 0.15 if normalize_text(query) in normalize_text(chunk_text) else 0.0
    # term-frequency saturation: repeated query terms signal topicality
    tf = sum(1 for t in tokenize(chunk_text) if t in q_tokens)
    tf_score = min(tf / 12.0, 1.0)
    return 0.55 * coverage + 0.25 * section_match + 0.20 * tf_score + phrase_bonus

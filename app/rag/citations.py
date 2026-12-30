"""Citation mapping: [S1]..[Sn] in the answer -> retrieved chunks."""
from __future__ import annotations

import re

_CITATION_RE = re.compile(r"\[(S\d+)\]")


def build_citations(chunks: list[dict]) -> list[dict]:
    """Assign stable S-labels to retrieved chunks (order preserved)."""
    citations = []
    for i, ch in enumerate(chunks, start=1):
        citations.append(
            {
                "label": f"S{i}",
                "chunk_id": ch["chunk_id"],
                "document_id": ch["document_id"],
                "document_title": ch["document_title"],
                "collection": ch.get("collection"),
                "section_title": ch.get("section_title"),
                "page_from": ch.get("page_from"),
                "page_to": ch.get("page_to"),
                "score": ch.get("score"),
                "snippet": (ch.get("text") or "")[:280],
            }
        )
    return citations


def extract_citation_labels(answer: str) -> list[str]:
    return _CITATION_RE.findall(answer or "")


def validate_citations(answer: str, citations: list[dict]) -> dict:
    """Check every [S#] in the answer maps to a real retrieved chunk."""
    labels = extract_citation_labels(answer)
    known = {c["label"] for c in citations}
    invalid = [label for label in labels if label not in known]
    return {
        "labels": labels,
        "invalid": invalid,
        "all_valid": len(invalid) == 0,
        "has_citation": len(labels) > 0,
    }

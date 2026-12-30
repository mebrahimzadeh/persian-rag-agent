"""Section-aware chunking.

Documents are Markdown-like text with ``#`` title and ``##`` section
headings. Chunks never cross a section boundary, keep the section title
and an estimated page number, and carry a small word overlap so facts
split across chunk boundaries remain retrievable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

WORDS_PER_PAGE = 450


@dataclass
class ChunkDraft:
    chunk_index: int
    section_title: str
    page_from: int
    page_to: int
    text: str
    token_count: int
    metadata: dict = field(default_factory=dict)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return [(section_title, body)] splitting on ## headings."""
    sections: list[tuple[str, str]] = []
    current_title = "مقدمه"
    current_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and not sections and not current_lines:
            continue  # document title line
        if stripped.startswith("## "):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = stripped[3:].strip() or "بدون عنوان"
            current_lines = []
        elif stripped.startswith("# "):
            continue
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_title, "\n".join(current_lines).strip()))
    return [(t, b) for t, b in sections if b]


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!؟?؛])\s+|\n{2,}", text.replace("\n", " "))
    return [p.strip() for p in parts if p and p.strip()]


def chunk_document(
    text: str, target_words: int = 150, overlap_words: int = 25
) -> list[ChunkDraft]:
    """Chunk a document by section, packing sentences to ~target_words."""
    chunks: list[ChunkDraft] = []
    words_before = 0
    for section_title, body in split_sections(text):
        sentences = _sentences(body)
        current: list[str] = []
        current_words = 0

        def flush() -> None:
            nonlocal current, current_words, words_before
            if not current:
                return
            chunk_text = " ".join(current).strip()
            wc = len(chunk_text.split())
            page_from = words_before // WORDS_PER_PAGE + 1
            page_to = (words_before + wc) // WORDS_PER_PAGE + 1
            chunks.append(
                ChunkDraft(
                    chunk_index=len(chunks),
                    section_title=section_title,
                    page_from=page_from,
                    page_to=page_to,
                    text=chunk_text,
                    token_count=wc,
                )
            )
            words_before += wc
            # keep an overlap tail for the next chunk of the same section
            tail = chunk_text.split()[-overlap_words:] if overlap_words else []
            current = [" ".join(tail)] if tail else []
            current_words = len(tail)

        for sent in sentences:
            sw = len(sent.split())
            if current and current_words + sw > target_words:
                flush()
            current.append(sent)
            current_words += sw
        # flush remainder without overlap tail duplication
        if current:
            chunk_text = " ".join(current).strip()
            # skip a chunk that is only the overlap tail of the previous one
            if chunks and chunk_text and chunk_text in chunks[-1].text:
                pass
            elif chunk_text:
                wc = len(chunk_text.split())
                page_from = words_before // WORDS_PER_PAGE + 1
                page_to = (words_before + wc) // WORDS_PER_PAGE + 1
                chunks.append(
                    ChunkDraft(
                        chunk_index=len(chunks),
                        section_title=section_title,
                        page_from=page_from,
                        page_to=page_to,
                        text=chunk_text,
                        token_count=wc,
                    )
                )
                words_before += wc
            current = []
            current_words = 0
    return chunks

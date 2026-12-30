"""Hybrid retrieval: BM25 (lexical) + hashing-embedding vector search,
fused with Reciprocal Rank Fusion (RRF), optional deterministic rerank.

ACL is enforced by the caller *before* retrieval: this module only ever
scores the chunks it is handed, and callers hand it only chunks from
collections the user's role may read. Unauthorized chunks therefore
never enter scoring, ranking, or the answer context.

Local mode keeps the index in memory (SQLite default). The Docker
Compose deployment defines PostgreSQL + pgvector; see README for the
honest split between the two paths.
"""
from __future__ import annotations

import math
from collections import Counter

from .embeddings import cosine, embed_text
from .normalize import content_tokens, tokenize
from .rerank import lexical_overlap, rerank_score


class BM25Index:
    """Okapi BM25 over a fixed chunk set."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c["text"]) for c in chunks]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if chunks else 0.0
        df: Counter = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(chunks)
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self.tf = [Counter(t) for t in self.doc_tokens]
        # Inverted index: term -> [(doc_index, term_frequency)]
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for idx, counter in enumerate(self.tf):
            for term, freq in counter.items():
                self.postings.setdefault(term, []).append((idx, freq))

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        q_tokens = tokenize(query)
        scores: dict[int, float] = {}
        avg = self.avg_len or 1
        for term in q_tokens:
            idf = self.idf.get(term, 0.0)
            if not idf:
                continue
            for idx, freq in self.postings.get(term, ()):
                dl = self.doc_len[idx] or 1
                denom = freq + self.k1 * (1 - self.b + self.b * dl / avg)
                scores[idx] = scores.get(idx, 0.0) + idf * (freq * (self.k1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


def vector_search(
    chunks: list[dict], query: str, top_k: int = 20
) -> list[tuple[int, float]]:
    q_vec = embed_text(query)
    scored = []
    for idx, chunk in enumerate(chunks):
        emb = chunk.get("embedding") or embed_text(chunk["text"])
        sim = cosine(q_vec, emb)
        if sim > 0:
            scored.append((idx, sim))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def rrf_fuse(
    rankings: list[list[tuple[int, float]]], k: int = 60
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion over ranked (index, score) lists."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (idx, _score) in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def idf_weighted_coverage(query: str, text: str, index: BM25Index) -> float:
    """Share of the query's information content (IDF mass) present in text.

    Absent query terms get maximal IDF, so a question whose key noun does
    not exist in the allowed corpus scores low even if generic words
    match. This is the grounding signal: answer only above a threshold.
    """
    q_tokens = set(content_tokens(query))
    if not q_tokens:
        return 0.0
    max_idf = max(index.idf.values(), default=1.0)
    text_tokens = set(tokenize(text))
    total = sum(index.idf.get(t, max_idf) for t in q_tokens)
    matched = sum(index.idf.get(t, max_idf) for t in q_tokens & text_tokens)
    return matched / total if total else 0.0


_BM25_CACHE: dict[tuple, BM25Index] = {}


def _bm25_for(chunks: list[dict]) -> BM25Index:
    """Cache the BM25 index per chunk-set (eval/chat reuse the same set)."""
    key = tuple(c["chunk_id"] for c in chunks)
    index = _BM25_CACHE.get(key)
    if index is None:
        if len(_BM25_CACHE) > 8:
            _BM25_CACHE.clear()
        index = BM25Index(chunks)
        _BM25_CACHE[key] = index
    return index


def retrieve(
    chunks: list[dict],
    query: str,
    top_k: int = 6,
    mode: str = "hybrid_rerank",
    candidate_k: int = 20,
) -> list[dict]:
    """Retrieve top_k chunks from the (already ACL-filtered) chunk set.

    mode: "vector" (baseline), "hybrid" (BM25+vector RRF),
    "hybrid_rerank" (hybrid + deterministic lexical rerank).
    """
    if not chunks or not query.strip():
        return []
    bm25 = _bm25_for(chunks)
    if mode == "vector":
        ranked = vector_search(chunks, query, top_k=candidate_k)
    elif mode in ("hybrid", "hybrid_rerank"):
        lexical = bm25.search(query, top_k=candidate_k)
        vector = vector_search(chunks, query, top_k=candidate_k)
        ranked = rrf_fuse([lexical, vector])
    else:
        raise ValueError(f"unknown retrieval mode: {mode}")

    candidates = ranked[: max(candidate_k, top_k)]
    results: list[dict] = []
    for idx, score in candidates:
        chunk = dict(chunks[idx])
        chunk["score"] = round(float(score), 6)
        chunk["lexical_overlap"] = round(lexical_overlap(query, chunk["text"]), 4)
        chunk["weighted_coverage"] = round(
            idf_weighted_coverage(query, chunk["text"], bm25), 4
        )
        if mode == "hybrid_rerank":
            chunk["rerank_score"] = round(
                rerank_score(query, chunk["text"], chunk.get("section_title", "")), 6
            )
        results.append(chunk)

    if mode == "hybrid_rerank":
        # Blend lexical rerank with the fused RRF score so reranking
        # refines the hybrid order instead of replacing it.
        max_rrf = max((c["score"] for c in results), default=1.0) or 1.0
        for chunk in results:
            chunk["final_score"] = round(
                0.65 * chunk["rerank_score"] + 0.35 * (chunk["score"] / max_rrf), 6
            )
        results.sort(key=lambda c: c["final_score"], reverse=True)
    return results[:top_k]

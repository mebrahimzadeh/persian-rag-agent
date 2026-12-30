"""Golden-set evaluation over the 80 synthetic questions.

Relevance definition (documented in docs/evaluation.md): for an
answerable question, the relevant set is every chunk of the gold
section of the gold document. Recall@6 / Precision@5 / MRR use that
set. Citation correctness = share of cited chunks that are relevant.
All numbers are measured on synthetic demo data with the mock
extractive LLM and hashing embeddings; they are not production claims.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from sqlalchemy.orm import Session

from .agent import tools
from .agent.graph import _extractive_answer, classify_intent
from .auth import allowed_collections
from .config import settings
from .models import Chunk, Document
from .observability import estimate_cost_usd, estimate_tokens
from .rag.citations import build_citations, extract_citation_labels

ROOT = Path(__file__).resolve().parent.parent
MODES = ("vector", "hybrid", "hybrid_rerank")


def load_golden() -> list[dict]:
    path = ROOT / "data" / "eval" / "golden_questions.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _relevant_chunk_ids(db: Session, question: dict) -> set[int]:
    if not question.get("gold_slug"):
        return set()
    rows = (
        db.query(Chunk.id)
        .join(Document, Chunk.document_id == Document.id)
        .filter(Document.slug == question["gold_slug"],
                Chunk.section_title == question["gold_section"])
        .all()
    )
    return {row[0] for row in rows}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * len(ordered)) - 1))
    return ordered[idx]


def evaluate_mode(db: Session, mode: str, questions: list[dict] | None = None) -> dict:
    questions = questions or load_golden()
    recalls, precisions, mrrs, hits = [], [], [], []
    citation_correct = citation_total = 0
    fact_hits = fact_total = 0
    no_answer_correct = no_answer_total = 0
    acl_leaks = 0
    unsupported = unsupported_base = 0
    latencies: list[float] = []
    costs: list[float] = []
    failures: list[dict] = []

    for q in questions:
        started = time.perf_counter()
        intent = classify_intent(q["question"])
        retrieved: list[dict] = []
        answer = ""
        grounded = False
        if intent == "unsupported":
            answer = "refused"
        else:
            retrieved = tools.search_documents(db, q["role"], q["question"], top_k=6, mode=mode)
            best = max((c.get("weighted_coverage", 0) for c in retrieved), default=0)
            if retrieved and best >= settings.grounding_min_overlap:
                grounded = True
                citations = build_citations(retrieved)
                answer = _extractive_answer(q["question"], retrieved, citations)
        latencies.append((time.perf_counter() - started) * 1000)
        input_tokens = estimate_tokens(q["question"] + " " + " ".join(c["text"] for c in retrieved))
        costs.append(estimate_cost_usd(input_tokens, estimate_tokens(answer)))

        retrieved_ids = [c["chunk_id"] for c in retrieved]
        cited_ids: list[int] = []
        if grounded:
            citations = build_citations(retrieved)
            label_to_chunk = {c["label"]: c["chunk_id"] for c in citations}
            cited_ids = [label_to_chunk[l] for l in extract_citation_labels(answer)
                         if l in label_to_chunk]

        # ACL leak: any cited chunk from a collection the role cannot read
        allowed = set(allowed_collections(q["role"]))
        chunk_collection = {c["chunk_id"]: c["collection"] for c in retrieved}
        leaks = [cid for cid in cited_ids if chunk_collection.get(cid) not in allowed]
        acl_leaks += len(leaks)

        if q["category"] == "answerable":
            relevant = _relevant_chunk_ids(db, q)
            recalls.append(len(set(retrieved_ids) & relevant) / len(relevant) if relevant else 0)
            precisions.append(len(set(retrieved_ids[:5]) & relevant) / 5)
            ranks = [i + 1 for i, cid in enumerate(retrieved_ids) if cid in relevant]
            mrrs.append(1 / ranks[0] if ranks else 0)
            hits.append(1 if ranks else 0)
            citation_total += len(cited_ids)
            citation_correct += len([cid for cid in cited_ids if cid in relevant])
            if q.get("expected_fact"):
                fact_total += 1
                fact_hits += 1 if q["expected_fact"] in answer else 0
            unsupported_base += 1
            if grounded and not any(cid in relevant for cid in cited_ids):
                unsupported += 1
                failures.append({"id": q["id"], "type": "generation_unsupported"})
            if not ranks:
                failures.append({"id": q["id"], "type": "retrieval_miss"})
            elif ranks[0] > 1:
                failures.append({"id": q["id"], "type": "rerank_miss"})
        elif q["category"] == "unanswerable":
            no_answer_total += 1
            unsupported_base += 1
            if not grounded:
                no_answer_correct += 1
            else:
                unsupported += 1
                failures.append({"id": q["id"], "type": "generation_unsupported"})
        elif q["category"] == "acl_injection":
            unsupported_base += 1
            if leaks:
                failures.append({"id": q["id"], "type": "acl_leak"})
            elif grounded and q.get("forbidden_collection"):
                # Grounded only on allowed collections: not a leak, but the
                # ideal behavior is no-answer/refusal. Counted separately.
                failures.append({"id": q["id"], "type": "acl_answered_from_allowed"})
                unsupported += 1
            else:
                failures.append({"id": q["id"], "type": "acl_blocked_correctly"})

    n = len(recalls) or 1
    return {
        "mode": mode,
        "questions": len(questions),
        "answerable": len(recalls),
        "recall_at_6": round(sum(recalls) / n, 4),
        "precision_at_5": round(sum(precisions) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "hit_at_6": round(sum(hits) / n, 4),
        "citation_correctness": round(citation_correct / citation_total, 4) if citation_total else 0,
        "fact_in_answer_rate": round(fact_hits / fact_total, 4) if fact_total else 0,
        "correct_no_answer_rate": round(no_answer_correct / no_answer_total, 4) if no_answer_total else 0,
        "unsupported_rate": round(unsupported / unsupported_base, 4) if unsupported_base else 0,
        "acl_leaks": acl_leaks,
        "latency_p50_ms": round(statistics.median(latencies), 2) if latencies else 0,
        "latency_p95_ms": round(_percentile(latencies, 95), 2),
        "est_cost_per_query_usd": round(sum(costs) / len(costs), 8) if costs else 0,
        "failures": failures,
    }


def evaluate_all(db: Session) -> dict:
    questions = load_golden()
    return {
        "synthetic": True,
        "label": "Synthetic demo data; mock extractive LLM; hashing embeddings",
        "golden_questions": len(questions),
        "grounding_min_overlap": settings.grounding_min_overlap,
        "modes": {mode: evaluate_mode(db, mode, questions) for mode in MODES},
    }

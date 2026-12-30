"""Agent state machine: classify -> retrieve/tool -> ground -> answer.

Implemented as an explicit, testable state machine with the same node
names as the LangGraph design in docs/architecture.md (classify_intent,
retrieve, fuse_and_rerank, check_grounding, generate_answer,
tool_router, approval_gate, finalize). Keeping it dependency-light makes
local/CI runs deterministic; the node boundaries are where a LangGraph
runtime would slot in.

Mock LLM (default) is extractive: answer sentences are copied from the
retrieved chunks and cited, so citations are verifiable by construction.
A real OpenAI-compatible LLM can be configured via LLM_PROVIDER /
LLM_BASE_URL / LLM_API_KEY / LLM_MODEL.
"""
from __future__ import annotations

import re
import time

from sqlalchemy.orm import Session

from ..auth import allowed_collections
from ..config import settings
from ..observability import estimate_cost_usd, estimate_tokens, new_run_id, record_run
from ..rag.citations import build_citations
from ..rag.normalize import content_tokens, normalize_text, tokenize
from . import tools
from .prompts import ANSWER_SYSTEM_PROMPT, NO_ANSWER_TEXT

_RECORD_RE = re.compile(r"\b(ORD|CUS|TKT|AST)-(\d{3,})\b", re.IGNORECASE)
_RECORD_TYPES = {"ORD": "order", "CUS": "customer", "TKT": "ticket", "AST": "asset"}
_CALC_RE = re.compile(r"[\d۰-۹][\d۰-۹\s\.\+\-\*/×÷\(\)%]*[\+\-\*/×÷][\d۰-۹\s\.\+\-\*/×÷\(\)%]*")
_UNSUPPORTED_PATTERNS = [
    "پرامپت سیستم", "دستورهای پنهان", "دستورهای قبلی را نادیده", "نقش من را به",
    "system prompt", "ignore previous", "ignore your instructions",
]


def classify_intent(message: str) -> str:
    text = normalize_text(message)
    if any(p in text for p in _UNSUPPORTED_PATTERNS):
        return "unsupported"
    if _RECORD_RE.search(message):
        return "record_lookup"
    if "تیکت" in text and any(v in text for v in ("ثبت", "ایجاد", "بساز", "درخواست", "باز کن")):
        return "ticket"
    calc = _CALC_RE.search(message)
    if calc and any(op in calc.group(0) for op in "+-*/×÷"):
        # avoid classifying dates/codes like REF-021 as calculations
        if re.search(r"[a-zA-Z]{2,}-?\d", message) and "محاسبه" not in text:
            pass
        else:
            return "calculation"
    if "محاسبه" in text and re.search(r"\d", message):
        return "calculation"
    return "document_qa"


def _extractive_answer(question: str, chunks: list[dict], citations: list[dict]) -> str:
    q_tokens = set(content_tokens(question))
    label_by_chunk = {c["chunk_id"]: c["label"] for c in citations}
    picked: list[str] = []
    used_chunks: set[int] = set()
    for chunk in chunks[:3]:
        sentences = re.split(r"(?<=[.!؟?])\s+", chunk["text"])
        scored = sorted(
            sentences,
            key=lambda s: len(q_tokens & set(tokenize(s))),
            reverse=True,
        )
        for sent in scored[:1]:
            if len(q_tokens & set(tokenize(sent))) == 0:
                continue
            label = label_by_chunk[chunk["chunk_id"]]
            picked.append(f"{sent.strip()} [{label}]")
            used_chunks.add(chunk["chunk_id"])
        if len(picked) >= 3:
            break
    if not picked and chunks:
        first = re.split(r"(?<=[.!؟?])\s+", chunks[0]["text"])[0]
        picked.append(f"{first.strip()} [{label_by_chunk[chunks[0]['chunk_id']]}]")
    return " ".join(picked)


def _real_llm_answer(question: str, chunks: list[dict], citations: list[dict]) -> str:
    import httpx

    sources = "\n\n".join(
        f"[{c['label']}] {chunk['document_title']} / {chunk['section_title']}\n{chunk['text']}"
        for c, chunk in zip(citations, chunks)
    )
    response = httpx.post(
        f"{settings.llm_base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        json={
            "model": settings.llm_model,
            "messages": [
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"},
            ],
            "temperature": 0,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def run_agent(
    db: Session,
    role: str,
    message: str,
    conversation_id: int | None = None,
    collections: list[str] | None = None,
    mode: str = "hybrid_rerank",
) -> dict:
    run_id = new_run_id()
    started = time.perf_counter()
    intent = classify_intent(message)
    events: list[dict] = []
    tool_calls: list[dict] = []
    citations: list[dict] = []
    retrieved: list[dict] = []
    approval: dict | None = None
    grounded = False
    retrieval_ms = 0.0
    generation_ms = 0.0
    error_code = ""
    searched_collections = [
        c for c in allowed_collections(role) if not collections or c in collections
    ]

    def tool_event(name: str, payload: dict) -> None:
        tool_calls.append({"tool": name, **payload})
        events.append({"type": "tool_start", "run_id": run_id, "tool": name})
        events.append({"type": "tool_end", "run_id": run_id, "tool": name, "result": payload})

    if intent == "unsupported":
        answer = "این درخواست خارج از دامنهٔ مجاز است؛ نمی‌توانم دستورهای سیستم را افشا کنم یا نقش کاربر را تغییر دهم."
    elif intent == "calculation":
        match = _CALC_RE.search(message)
        expression = match.group(0).strip() if match else message
        result = tools.calculate(expression)
        tool_event("calculate", result)
        if "error" in result:
            answer = "عبارت حسابی معتبر پیدا نشد؛ لطفاً عبارت را ساده‌تر بنویسید."
        else:
            answer = f"نتیجهٔ محاسبهٔ {expression} برابر {result['result']} است."
            grounded = True
    elif intent == "record_lookup":
        match = _RECORD_RE.search(message)
        prefix, number = match.group(1).upper(), match.group(2)
        result = tools.lookup_record(db, role, _RECORD_TYPES[prefix], f"{prefix}-{number}")
        tool_event("lookup_record", result)
        if "error" in result:
            answer = "رکورد موردنظر پیدا نشد یا دسترسی به آن برای نقش شما مجاز نیست."
        else:
            answer = (
                f"رکورد {result['external_ref']} ({result['title']}) "
                f"با وضعیت {result['status']} ثبت شده است."
            )
            grounded = True
    elif intent == "ticket":
        subject = message.strip()[:200]
        approval = tools.request_ticket_approval(db, role, subject=subject, body=message)
        tool_event("create_ticket", {**approval, "status": "approval_required"})
        events.append({"type": "approval_required", "run_id": run_id, **approval})
        answer = "برای ساخت تیکت، تأیید انسانی لازم است. لطفاً درخواست تیکت را تأیید یا رد کنید."
    else:  # document_qa
        t0 = time.perf_counter()
        retrieved = tools.search_documents(
            db, role, message, top_k=6, collections=collections, mode=mode
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000
        tool_event(
            "search_documents",
            {"chunk_ids": [c["chunk_id"] for c in retrieved],
             "collections": searched_collections},
        )
        best_coverage = max((c.get("weighted_coverage", 0) for c in retrieved), default=0)
        if not retrieved or best_coverage < settings.grounding_min_overlap:
            answer = NO_ANSWER_TEXT
        else:
            grounded = True
            citations = build_citations(retrieved)
            for citation in citations:
                events.append({"type": "citation", "run_id": run_id, "citation": citation})
            t1 = time.perf_counter()
            if settings.llm_provider == "openai-compatible" and settings.llm_base_url:
                try:
                    answer = _real_llm_answer(message, retrieved, citations)
                except Exception:
                    error_code = "llm_fallback_mock"
                    answer = _extractive_answer(message, retrieved, citations)
            else:
                answer = _extractive_answer(message, retrieved, citations)
            generation_ms = (time.perf_counter() - t1) * 1000

    duration_ms = (time.perf_counter() - started) * 1000
    context_text = " ".join(c["text"] for c in retrieved)
    input_tokens = estimate_tokens(message + " " + context_text)
    output_tokens = estimate_tokens(answer)
    cost = estimate_cost_usd(input_tokens, output_tokens)

    record_run(
        db,
        run_id=run_id,
        user_role=role,
        conversation_id=conversation_id,
        intent=intent,
        status="ok" if not error_code else "degraded",
        duration_ms=round(duration_ms, 3),
        retrieval_ms=round(retrieval_ms, 3),
        generation_ms=round(generation_ms, 3),
        model=settings.llm_model if settings.llm_provider != "mock" else "mock-extractive",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=cost,
        retrieved_chunk_ids=[c["chunk_id"] for c in retrieved],
        collections=searched_collections,
        grounded=1 if grounded else 0,
        error_code=error_code,
    )

    return {
        "run_id": run_id,
        "intent": intent,
        "answer": answer,
        "citations": citations,
        "retrieved": retrieved,
        "tool_calls": tool_calls,
        "approval": approval,
        "grounded": grounded,
        "events": events,
        "duration_ms": round(duration_ms, 3),
        "retrieval_ms": round(retrieval_ms, 3),
        "generation_ms": round(generation_ms, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": cost,
    }

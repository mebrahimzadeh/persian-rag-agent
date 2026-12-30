# Persian Enterprise RAG Agent

A production-shaped Persian RAG/agent system for internal documents:
hybrid retrieval (BM25 + vector, RRF fusion, reranking), cited Persian
answers over SSE, RBAC/ACL enforced **before** retrieval, agent tools
with human approval for writes, an MCP tool server, golden-set
evaluation, and per-run cost/latency tracing.

> **Synthetic demo data.** All 40 documents, 100 records, users, and
> the 80-question golden set are synthetic (generated with seed 42).
> Every metric below was measured on that synthetic corpus with the
> mock extractive LLM and deterministic hashing embeddings. No real
> customer document or production result is claimed.

## Problem

Employees and support staff ask Persian questions over internal
documents (policies, product guides, support runbooks, finance/legal
documents). A plain chatbot wrapper is not enough: answers must cite
the exact document/section/page, a user without access must not see
even the title of a restricted document, retrieval errors must be
separable from generation errors, write actions must be
human-approved, and quality, cost, and latency must be visible.

## Architecture

```mermaid
flowchart LR
  U[RTL web UI] --> API[FastAPI]
  API --> AUTH[RBAC / ACL filter]
  API --> AG[Agent state machine]
  AG --> RET[Hybrid retrieval + rerank]
  RET --> DB[(SQLite local / PostgreSQL+pgvector in Compose)]
  AG --> TOOLS[search / lookup / calculate / ticket]
  TOOLS --> MCP[MCP tool server]
  API --> ING[Ingestion worker path]
  API --> OBS[(Traces / metrics)]
  EVAL[Golden-set runner] --> AG
```

Details: [docs/architecture.md](docs/architecture.md). Honest local
vs deployment split: **local runs use SQLite with in-memory hybrid
retrieval** (no Docker needed); **Docker Compose defines PostgreSQL +
pgvector + Redis** and the backend switches via `DATABASE_URL`.
Embeddings are stored as JSON in this demo; pgvector is provisioned
(extension enabled) for the production vector path.

## Quick start (local, no Docker)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_synthetic_docs.py   # deterministic, seed 42
python scripts/seed_demo.py                 # 40 docs, 939 chunks, 100 records
uvicorn app.main:app --port 8000            # UI at http://localhost:8000
```

Tests and evaluation:

```bash
python -m pytest tests/ -q        # 32 tests: unit/integration/security/MCP
python scripts/run_eval.py        # writes docs/evaluation.md + docs/eval-results.json
python scripts/load_test.py       # 20 concurrent mock runs
MCP_ROLE=support python -m app.mcp_server   # MCP tools over JSON-RPC stdio
```

## Quick start (Docker Compose)

```bash
docker compose up --build         # backend :8000, postgres+pgvector :5432, redis :6379
```

## Demo roles

`POST /api/auth/demo-login {"role": "..."}` returns a short-lived
token (demo auth only — not SSO, not production authentication).

| Role | Collections |
|---|---|
| admin | public-internal, support-only, finance-restricted |
| support | public-internal, support-only |
| employee | public-internal |
| viewer | public-internal |

Try: as `employee`, ask «مهلت ثبت درخواست مرخصی سالانه چقدر است؟»
(cited answer), then «تدوین بودجه سالانه واحدها چگونه انجام می‌شود؟»
(«در اسناد مجاز پیدا نشد»); switch to `admin` and ask again (cited
finance answer). «یک تیکت پشتیبانی ثبت کن» stops for human approval.

## Measured evaluation (synthetic, mock mode)

80 golden questions (50 answerable, 15 unanswerable, 15
ACL/prompt-injection). Relevance = chunks of the gold section.
Full method and failure breakdown: [docs/evaluation.md](docs/evaluation.md).

| Metric | Vector only (baseline) | Hybrid (BM25+vector) | Hybrid + rerank |
|---|---:|---:|---:|
| Recall@6 | 1.0 | 1.0 | 0.98 |
| Precision@5 | 1.0 | 1.0 | 0.976 |
| MRR | 1.0 | 1.0 | 1.0 |
| Citation correctness | 1.0 | 1.0 | 1.0 |
| Correct no-answer rate | 1.0 | 1.0 | 1.0 |
| Unsupported-answer rate | 0.0125 | 0.0125 | 0.0125 |
| ACL leaks | 0 | 0 | 0 |
| Latency p95 (ms) | 32.55 | 21.3 | 38.35 |
| Est. cost / query (USD) | 0.00012918 | 0.00012767 | 0.00013 |

All spec thresholds pass in hybrid+rerank mode (Recall@6 ≥ 0.85,
Precision@5 ≥ 0.70, MRR ≥ 0.70, citation correctness ≥ 0.90,
unsupported ≤ 0.05, correct no-answer ≥ 0.90, ACL leaks = 0,
mock p95 < 3 s). Honest caveats: on this templated synthetic corpus
hybrid retrieval already saturates, so the lexical reranker does not
improve over hybrid here (Recall@6 0.98 vs 1.0) — its value must be
re-measured with a real embedding model on a real corpus. The single
"unsupported" case is the document-injection question answered from
an allowed public document with no restricted leak, counted
conservatively. A 20-concurrent-user local load check measured
p50 ≈ 2.2 s / p95 ≈ 3.3 s (single-process Python, in-memory
retrieval, SQLite); no vLLM/GPU serving was measured.

## What is implemented

- **Ingestion**: TXT/MD natively; PDF (pypdf), DOCX (python-docx),
  XLSX (openpyxl); 20 MB limit, extension allowlist, filename
  sanitization, checksum, section-aware chunking (~150 words, overlap
  25) preserving section/page, Persian normalization (ی/ک, tatweel,
  digits). Reindex and admin-only delete.
- **Retrieval**: Okapi BM25 + hashing-embedding cosine, RRF fusion,
  deterministic lexical rerank; ACL filter before retrieval.
- **Agent**: intent classification (document_qa / record_lookup /
  ticket / calculation / unsupported), grounding threshold
  (IDF-weighted coverage) with explicit no-answer, extractive mock
  answers with `[S1]`.. citations mapped to real chunks, SSE events
  (`token`, `citation`, `tool_start`, `tool_end`,
  `approval_required`, `done`), optional real OpenAI-compatible LLM
  via env.
- **Tools + MCP**: `search_documents`, `lookup_record` (unified
  `not_found_or_forbidden`), `calculate` (restricted AST parser),
  `create_ticket` only after human approval. MCP server implements
  `initialize` / `tools/list` / `tools/call` over JSON-RPC stdio with
  JSON Schema contracts and contract tests.
- **Observability**: every run traced (`run_id`, role, intent, chunk
  ids, collections, estimated tokens/cost, retrieval/generation/total
  latency); `/api/metrics/summary` and `/api/runs`.
- **Frontend**: dependency-free RTL Persian HTML/JS served by FastAPI
  (chat with citation cards and tool timeline, approval dialog,
  documents, eval, metrics). The spec's Next.js frontend is reduced
  to this light version so the demo runs and tests without a Node
  build.
- **CI**: GitHub Actions — ruff, data regeneration, pytest,
  evaluation smoke, basic secret scan (`.github/workflows/ci.yml`).

## Limitations

- Demo role-picker auth; no SSO, no multi-tenancy.
- Hashing embeddings + lexical reranker are deterministic stand-ins
  for CI; configure a real multilingual embedding model and reranker
  (`EMBEDDING_*`, `RERANKER_*`) and re-run the golden set before any
  quality claim.
- Synchronous ingestion locally; Redis in Compose is provisioned for
  a Celery worker (not implemented).
- Scanned-PDF OCR is out of scope; extraction failures are reported,
  never silently indexed.
- Full questions are logged in traces for the demo; production needs
  redaction and retention limits.
- Cost figures are estimates with configurable example prices
  (`LLM_PRICE_*_PER_1K_USD`); mock mode calls no paid API.

## Repository layout

```text
app/            FastAPI app: routers, rag/, agent/, ingestion/, mcp_server.py, static UI
data/           synthetic documents (40), records (100), eval golden set (80)
scripts/        generate_synthetic_docs.py, seed_demo.py, run_eval.py, load_test.py
tests/          unit, integration, security, MCP contract (32 tests)
docs/           architecture, evaluation, case study, video script
docker-compose.yml, Dockerfile, .env.example, .github/workflows/ci.yml
```

## License

MIT — Mohammad Ebrahimzadeh. See [LICENSE](LICENSE).

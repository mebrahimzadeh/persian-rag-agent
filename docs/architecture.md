# Architecture

> Synthetic demo data throughout. Local mode runs without Docker:
> SQLite + in-memory hybrid retrieval + mock extractive LLM +
> deterministic hashing embeddings. Docker Compose defines the
> deployment stack (PostgreSQL + pgvector + Redis).

```mermaid
flowchart LR
  U[RTL web UI - HTML/JS served by FastAPI] --> API[FastAPI]
  API --> AUTH[Demo RBAC / ACL filter]
  API --> AG[Agent state machine]
  AG --> RET[Hybrid retrieval: BM25 + vector, RRF, rerank]
  RET --> DB[(SQLite local / PostgreSQL+pgvector in Compose)]
  AG --> TOOLS[Tools: search, lookup, calculate, ticket]
  TOOLS --> MCP[MCP tool server - JSON-RPC stdio]
  API --> ING[Ingestion: extract, chunk, embed]
  ING --> DB
  API --> OBS[(agent_runs traces / metrics)]
  EVAL[Golden-set runner - 80 questions] --> AG
  EVAL --> OBS
```

## Security principle

ACL is enforced **before** retrieval: `load_allowed_chunks` only ever
loads chunks from collections the user's role may read, so an
unauthorized chunk cannot enter scoring, ranking, citations, or the
answer context. The same check lives inside every tool and the MCP
server. Restricted documents return 404 (existence is not revealed),
and restricted records return a unified `not_found_or_forbidden`.

Roles and collections:

| Role | public-internal | support-only | finance-restricted |
|---|---|---|---|
| admin | read/write | read | read |
| support | read | read | — |
| employee | read | — | — |
| viewer | read | — | — |

## Request flow (document QA)

1. `classify_intent` — document_qa / record_lookup / ticket /
   calculation / unsupported (rule-based, deterministic).
2. `retrieve` — BM25 (Okapi, inverted index) and hashing-embedding
   cosine search, each top-20 over ACL-allowed chunks only.
3. `fuse_and_rerank` — Reciprocal Rank Fusion, then a deterministic
   lexical reranker (query coverage + section-title match + term
   frequency) blended with the RRF score; top-6 out.
4. `check_grounding` — if the best chunk's IDF-weighted query
   coverage is below the threshold (default 0.45), answer
   «در اسناد مجاز پیدا نشد» instead of guessing.
5. `generate_answer` — mock mode is extractive (sentences copied from
   retrieved chunks, cited `[S1]`..); a real OpenAI-compatible LLM can
   be configured via `LLM_PROVIDER`/`LLM_BASE_URL`/`LLM_MODEL`.
6. `approval_gate` — ticket creation stops for human approval.
7. `finalize` — persist message, citations, tool calls, and an
   `agent_runs` trace (run_id, role, intent, chunk ids, collections,
   estimated tokens/cost, retrieval/generation/total latency).

The agent is an explicit state machine with the node boundaries above;
a LangGraph runtime would slot into the same boundaries. This keeps
local/CI runs deterministic and dependency-light.

## Persian text handling

Normalization (applied identically to documents and queries): Arabic
ي/ك → Persian ی/ک, tatweel removal, diacritic removal, Persian/Arabic
digits → Latin, ZWNJ → space for tokenization. Original text is kept
for display. Chunking is section-aware (never crosses a `##` heading),
~150 words per chunk with 25-word overlap, preserving section title
and estimated page. Embeddings in mock mode are signed feature
hashing over word tokens + character 3-grams (dim 256, deterministic).

## Data model

`users`, `collections`, `collection_access`, `documents`, `chunks`
(embedding as JSON text so one schema runs on SQLite and PostgreSQL),
`conversations`, `messages`, `tickets`, `approvals`, `records`,
`agent_runs`, `eval_runs`. In Compose, PostgreSQL runs the
`pgvector/pgvector:pg16` image with the `vector` extension enabled;
moving embeddings into a `vector` column with an ANN index is the
production step and is intentionally not claimed as done here.

## Tools and MCP

`search_documents`, `lookup_record`, `calculate` (restricted AST
parser — no eval, no names, no calls), `create_ticket` (approval
required), `approve_ticket`. The MCP server (`app/mcp_server.py`)
implements the core MCP contract over JSON-RPC 2.0 stdio
(`initialize`, `tools/list`, `tools/call`) with JSON Schema tool
definitions; the `mcp` package is not required. Role comes from
`MCP_ROLE`; ACL applies identically.

## Observability

Every run is traced in `agent_runs`; `/api/metrics/summary` exposes
run count, grounded/no-answer rate, p50/p95 latency, token totals,
estimated cost and cost per 100 queries, tickets, errors, and
breakdowns by intent/role. Langfuse/OpenTelemetry can be attached
behind `app/observability.py` via `LANGFUSE_*` /
`OTEL_EXPORTER_OTLP_ENDPOINT`. Cost figures are estimates with
configurable example prices; mock mode calls no paid API.

## Known limits of this demo

- Demo auth is a role picker with short-lived HMAC tokens — not SSO,
  not production authentication.
- Hashing embeddings and the lexical reranker are deterministic
  stand-ins; real Persian embedding/reranker quality must be measured
  on a real corpus before any production claim.
- Ingestion is synchronous locally; Redis is provisioned in Compose
  for a Celery worker, which is not implemented here.
- Frontend is a dependency-free RTL HTML/JS page served by FastAPI
  (the spec's Next.js frontend reduced to a light version so the demo
  runs and tests without a Node build).
- Scanned-PDF OCR, multi-tenancy, and fine-tuning are out of scope.

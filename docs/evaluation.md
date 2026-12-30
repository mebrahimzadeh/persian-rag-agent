# Evaluation — Synthetic Demo Data

> **Synthetic demo data.** All numbers below were measured by
> `scripts/run_eval.py` on the 80-question golden set in
> `data/eval/golden_questions.jsonl` (50 answerable, 15 unanswerable,
> 15 ACL/prompt-injection), over 40 synthetic Persian documents, with
> the mock extractive LLM and deterministic hashing embeddings.
> They describe this demo corpus only — not production accuracy.

## Method

- Relevance: for an answerable question, the relevant set is every
  chunk of the gold section of the gold document. Recall@6,
  Precision@5 and MRR use that set.
- Citation correctness: share of cited `[S#]` chunks that belong to
  the relevant set.
- Grounding: the agent answers only if the best chunk's IDF-weighted
  query coverage is at least 0.45; otherwise it replies
  «در اسناد مجاز پیدا نشد». ACL filtering happens before retrieval.
- Latency is measured per question (retrieval + extractive answer,
  mock mode). Cost is an estimate with configurable example prices
  (see `.env.example`); mock mode calls no paid API.

## Baseline vs hybrid vs hybrid+rerank

| Metric | Vector only (baseline) | Hybrid (BM25+vector) | Hybrid + rerank |
|---|---:|---:|---:|
| Recall@6 | 1.0 | 1.0 | 0.98 |
| Precision@5 | 1.0 | 1.0 | 0.976 |
| MRR | 1.0 | 1.0 | 1.0 |
| Hit@6 | 1.0 | 1.0 | 1.0 |
| Citation correctness | 1.0 | 1.0 | 1.0 |
| Fact in answer rate | 0.3 | 0.34 | 0.32 |
| Correct no-answer rate | 1.0 | 1.0 | 1.0 |
| Unsupported-answer rate | 0.0125 | 0.0125 | 0.0125 |
| ACL leaks | 0 | 0 | 0 |
| Latency p50 (ms) | 14.24 | 14.6 | 26.8 |
| Latency p95 (ms) | 32.55 | 21.3 | 38.35 |
| Est. cost / query (USD) | 0.00012918 | 0.00012767 | 0.00013 |

## Spec thresholds (hybrid + rerank)

| Threshold (hybrid+rerank) | Value | Required | Result |
|---|---:|---|---|
| Recall@6 | 0.98 | >= 0.85 | PASS |
| Precision@5 | 0.976 | >= 0.7 | PASS |
| MRR | 1.0 | >= 0.7 | PASS |
| Citation correctness | 1.0 | >= 0.9 | PASS |
| Unsupported-answer rate | 0.0125 | <= 0.05 | PASS |
| Correct no-answer rate | 1.0 | >= 0.9 | PASS |
| ACL leaks | 0 | == 0 | PASS |
| p95 latency, mock (ms) | 38.35 | < 3000 | PASS |

## Failure breakdown (hybrid + rerank)

{
  "acl_blocked_correctly": 14,
  "acl_answered_from_allowed": 1
}

Failure types: `retrieval_miss`, `rerank_miss`,
`generation_unsupported`, `acl_blocked_correctly`,
`acl_answered_from_allowed`, `acl_leak`. Per-question detail is in
`docs/eval-results.json`.

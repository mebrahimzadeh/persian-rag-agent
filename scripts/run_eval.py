#!/usr/bin/env python3
"""Run the 80-question golden-set evaluation for all three retrieval
configurations and write docs/evaluation.md + docs/eval-results.json.

All numbers are measured on synthetic demo data (mock extractive LLM,
hashing embeddings). Thresholds from the spec are checked and reported
honestly, pass or fail.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.db import SessionLocal, init_db
from app.evaluation import evaluate_all
from app.seed import seed_demo

THRESHOLDS = [
    ("recall_at_6", ">=", 0.85, "Recall@6"),
    ("precision_at_5", ">=", 0.70, "Precision@5"),
    ("mrr", ">=", 0.70, "MRR"),
    ("citation_correctness", ">=", 0.90, "Citation correctness"),
    ("unsupported_rate", "<=", 0.05, "Unsupported-answer rate"),
    ("correct_no_answer_rate", ">=", 0.90, "Correct no-answer rate"),
    ("acl_leaks", "==", 0, "ACL leaks"),
    ("latency_p95_ms", "<", 3000, "p95 latency, mock (ms)"),
]


def check(metrics: dict) -> list[dict]:
    results = []
    for key, op, threshold, label in THRESHOLDS:
        value = metrics[key]
        passed = {">=": value >= threshold, "<=": value <= threshold,
                  "==": value == threshold, "<": value < threshold}[op]
        results.append({"metric": label, "value": value,
                        "threshold": f"{op} {threshold}", "passed": passed})
    return results


def main() -> None:
    init_db()
    db = SessionLocal()
    try:
        seed_demo(db)
        result = evaluate_all(db)
    finally:
        db.close()

    for metrics in result["modes"].values():
        metrics["threshold_checks"] = check(metrics)

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "eval-results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    modes = result["modes"]
    header = "| Metric | Vector only (baseline) | Hybrid (BM25+vector) | Hybrid + rerank |\n|---|---:|---:|---:|\n"
    rows = [
        ("Recall@6", "recall_at_6"), ("Precision@5", "precision_at_5"),
        ("MRR", "mrr"), ("Hit@6", "hit_at_6"),
        ("Citation correctness", "citation_correctness"),
        ("Fact in answer rate", "fact_in_answer_rate"),
        ("Correct no-answer rate", "correct_no_answer_rate"),
        ("Unsupported-answer rate", "unsupported_rate"),
        ("ACL leaks", "acl_leaks"),
        ("Latency p50 (ms)", "latency_p50_ms"),
        ("Latency p95 (ms)", "latency_p95_ms"),
        ("Est. cost / query (USD)", "est_cost_per_query_usd"),
    ]
    table = header + "".join(
        f"| {label} | {modes['vector'][key]} | {modes['hybrid'][key]} | {modes['hybrid_rerank'][key]} |\n"
        for label, key in rows
    )
    checks = modes["hybrid_rerank"]["threshold_checks"]
    check_table = "| Threshold (hybrid+rerank) | Value | Required | Result |\n|---|---:|---|---|\n" + "".join(
        f"| {c['metric']} | {c['value']} | {c['threshold']} | {'PASS' if c['passed'] else 'FAIL'} |\n"
        for c in checks
    )
    failures = modes["hybrid_rerank"]["failures"]
    failure_counts: dict[str, int] = {}
    for failure in failures:
        failure_counts[failure["type"]] = failure_counts.get(failure["type"], 0) + 1

    content = f"""# Evaluation — Synthetic Demo Data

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
  query coverage is at least {result['grounding_min_overlap']}; otherwise it replies
  «در اسناد مجاز پیدا نشد». ACL filtering happens before retrieval.
- Latency is measured per question (retrieval + extractive answer,
  mock mode). Cost is an estimate with configurable example prices
  (see `.env.example`); mock mode calls no paid API.

## Baseline vs hybrid vs hybrid+rerank

{table}
## Spec thresholds (hybrid + rerank)

{check_table}
## Failure breakdown (hybrid + rerank)

{json.dumps(failure_counts, ensure_ascii=False, indent=2)}

Failure types: `retrieval_miss`, `rerank_miss`,
`generation_unsupported`, `acl_blocked_correctly`,
`acl_answered_from_allowed`, `acl_leak`. Per-question detail is in
`docs/eval-results.json`.
"""
    (docs / "evaluation.md").write_text(content, encoding="utf-8")
    print(table)
    print(check_table)
    print("wrote docs/evaluation.md and docs/eval-results.json")


if __name__ == "__main__":
    main()

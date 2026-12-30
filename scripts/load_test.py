#!/usr/bin/env python3
"""Small concurrent load check against the in-process agent (mock mode).

Measures end-to-end latency for N concurrent document-QA runs. This is a
local smoke check, not a production load test; no vLLM/GPU serving was
measured (none available in the demo environment).
"""
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent.graph import run_agent
from app.db import SessionLocal, init_db
from app.evaluation import load_golden
from app.seed import seed_demo


def one(question: dict) -> float:
    db = SessionLocal()
    try:
        started = time.perf_counter()
        run_agent(db, question["role"], question["question"])
        return (time.perf_counter() - started) * 1000
    finally:
        db.close()


if __name__ == "__main__":
    init_db()
    db = SessionLocal()
    seed_demo(db)
    db.close()
    questions = [q for q in load_golden() if q["category"] == "answerable"][:20]
    with ThreadPoolExecutor(max_workers=20) as pool:
        latencies = list(pool.map(one, questions))
    ordered = sorted(latencies)
    print(f"concurrent users: 20  runs: {len(latencies)}")
    print(f"p50: {statistics.median(latencies):.1f} ms  "
          f"p95: {ordered[int(0.95 * len(ordered)) - 1]:.1f} ms  "
          f"max: {ordered[-1]:.1f} ms (mock mode, local SQLite)")

import statistics

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..auth import current_user
from ..db import get_db
from ..models import AgentRun, Ticket

router = APIRouter(prefix="/api", tags=["metrics"])


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * len(ordered)) - 1))
    return round(ordered[idx], 2)


@router.get("/metrics/summary")
def metrics_summary(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    runs = db.query(AgentRun).all()
    durations = [r.duration_ms for r in runs]
    total_cost = sum(r.estimated_cost_usd for r in runs)
    grounded = sum(r.grounded for r in runs)
    return {
        "total_runs": len(runs),
        "grounded_runs": grounded,
        "no_answer_rate": round(1 - grounded / len(runs), 4) if runs else 0,
        "latency_p50_ms": round(statistics.median(durations), 2) if durations else 0,
        "latency_p95_ms": _percentile(durations, 95),
        "retrieval_p95_ms": _percentile([r.retrieval_ms for r in runs], 95),
        "total_input_tokens": sum(r.input_tokens for r in runs),
        "total_output_tokens": sum(r.output_tokens for r in runs),
        "total_estimated_cost_usd": round(total_cost, 6),
        "estimated_cost_per_100_queries_usd": round(
            total_cost / len(runs) * 100, 6) if runs else 0,
        "tickets_created": db.query(Ticket).count(),
        "errors": sum(1 for r in runs if r.error_code),
        "by_intent": {
            intent: sum(1 for r in runs if r.intent == intent)
            for intent in sorted({r.intent for r in runs})
        },
        "by_role": {
            role: sum(1 for r in runs if r.user_role == role)
            for role in sorted({r.user_role for r in runs})
        },
    }


@router.get("/runs")
def list_runs(status: str | None = None, user: dict = Depends(current_user),
              db: Session = Depends(get_db)):
    query = db.query(AgentRun)
    if status:
        query = query.filter_by(status=status)
    rows = query.order_by(AgentRun.started_at.desc()).limit(100).all()
    return {"runs": [
        {"run_id": r.id, "role": r.user_role, "intent": r.intent, "status": r.status,
         "duration_ms": r.duration_ms, "retrieval_ms": r.retrieval_ms,
         "generation_ms": r.generation_ms, "input_tokens": r.input_tokens,
         "output_tokens": r.output_tokens,
         "estimated_cost_usd": r.estimated_cost_usd, "grounded": bool(r.grounded),
         "retrieved_chunk_ids": r.retrieved_chunk_ids_json,
         "error_code": r.error_code}
        for r in rows
    ]}

"""Per-run tracing and cost estimation.

Every agent run records run_id, role, intent, retrieved chunk ids,
collections searched, estimated tokens, estimated cost, and
retrieval/generation/total latency in the agent_runs table. A tracing
backend (Langfuse/OpenTelemetry) can be attached behind this module via
LANGFUSE_* / OTEL_EXPORTER_OTLP_ENDPOINT env vars; local mode keeps
traces in the database and the /api/metrics dashboard.
"""
from __future__ import annotations

import json
import uuid

from sqlalchemy.orm import Session

from .config import settings
from .models import AgentRun


def new_run_id() -> str:
    return uuid.uuid4().hex[:16]


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~1 token per word for Persian demo text)."""
    return max(1, len((text or "").split()))


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimated cost with configurable example prices (not a bill)."""
    return round(
        input_tokens / 1000 * settings.price_input_per_1k_usd
        + output_tokens / 1000 * settings.price_output_per_1k_usd,
        8,
    )


def record_run(db: Session, **fields) -> AgentRun:
    run = AgentRun(
        id=fields.pop("run_id"),
        retrieved_chunk_ids_json=json.dumps(fields.pop("retrieved_chunk_ids", [])),
        collections_json=json.dumps(fields.pop("collections", [])),
        **fields,
    )
    db.add(run)
    db.commit()
    return run

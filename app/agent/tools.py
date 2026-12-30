"""Agent tools with ACL enforced inside every tool.

- search_documents: hybrid retrieval over collections the role may read
  (ACL filter applied before retrieval, never after).
- lookup_record: returns the record only if the role may see it;
  otherwise a unified not_found_or_forbidden error that does not reveal
  whether the record exists.
- calculate: arithmetic via a restricted AST parser; no eval, no names,
  no calls.
- create_ticket: write action, only executed after human approval.
  Calling it without an approved approval_id raises PermissionError.
"""
from __future__ import annotations

import ast
import json
import operator
import uuid

from sqlalchemy.orm import Session

from ..auth import allowed_collections
from ..models import Approval, Chunk, Collection, Document, Record, Ticket
from ..rag.retrieval import retrieve

ROLE_RANK = {"viewer": 0, "employee": 1, "support": 2, "admin": 3}


_CHUNK_CACHE: dict[tuple, list[dict]] = {}


def load_allowed_chunks(db: Session, role: str, collections: list[str] | None = None) -> list[dict]:
    """All chunks from collections the role may read (ACL before retrieval).

    Cached in memory per (role, collections, corpus version); the corpus
    version is (chunk count, max chunk id) so uploads invalidate it.
    """
    allowed = allowed_collections(role)
    if collections:
        allowed = [c for c in allowed if c in collections]
    from sqlalchemy import func

    version = db.query(func.count(Chunk.id), func.max(Chunk.id)).one()
    cache_key = (role, tuple(sorted(allowed)), version[0], version[1])
    cached = _CHUNK_CACHE.get(cache_key)
    if cached is not None:
        return cached
    rows = (
        db.query(Chunk, Document, Collection)
        .join(Document, Chunk.document_id == Document.id)
        .join(Collection, Document.collection_id == Collection.id)
        .filter(Collection.name.in_(allowed))
        .all()
    )
    result = [
        {
            "chunk_id": chunk.id,
            "document_id": doc.id,
            "document_title": doc.title,
            "slug": doc.slug,
            "collection": collection.name,
            "section_title": chunk.section_title,
            "page_from": chunk.page_from,
            "page_to": chunk.page_to,
            "text": chunk.text,
            "embedding": chunk.embedding,
        }
        for chunk, doc, collection in rows
    ]
    if len(_CHUNK_CACHE) > 16:
        _CHUNK_CACHE.clear()
    _CHUNK_CACHE[cache_key] = result
    return result


def search_documents(
    db: Session, role: str, query: str, top_k: int = 6,
    collections: list[str] | None = None, mode: str = "hybrid_rerank",
) -> list[dict]:
    chunks = load_allowed_chunks(db, role, collections)
    return retrieve(chunks, query, top_k=top_k, mode=mode)


def lookup_record(db: Session, role: str, record_type: str, external_ref: str) -> dict:
    record = (
        db.query(Record)
        .filter_by(record_type=record_type, external_ref=external_ref)
        .first()
    )
    if record is None or ROLE_RANK.get(role, 0) < ROLE_RANK.get(record.owner_role, 99):
        # Unified error: never reveal whether a restricted record exists.
        return {"error": "not_found_or_forbidden", "record_type": record_type,
                "external_ref": external_ref}
    return {
        "record_type": record.record_type,
        "external_ref": record.external_ref,
        "title": record.title,
        "status": record.status,
        "payload": json.loads(record.payload_json or "{}"),
    }


_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def calculate(expression: str) -> dict:
    """Safe arithmetic evaluation with a restricted AST parser."""
    expr = (expression or "").strip()
    if not expr or len(expr) > 200:
        return {"error": "invalid_expression"}
    # Persian digits -> Latin
    for i in range(10):
        expr = expr.replace(chr(0x06F0 + i), str(i)).replace(chr(0x0660 + i), str(i))
    expr = expr.replace("×", "*").replace("÷", "/").replace(",", "")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return {"error": "invalid_expression"}

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            if isinstance(node.op, ast.Pow) and abs(_eval(node.right)) > 10:
                raise ValueError("exponent too large")
            return _OPERATORS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](_eval(node.operand))
        raise ValueError("disallowed syntax")

    try:
        value = _eval(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return {"error": "invalid_expression"}
    return {"expression": expression, "result": value}


def request_ticket_approval(
    db: Session, role: str, subject: str, body: str = "", priority: str = "normal"
) -> dict:
    """Create a pending approval; the ticket itself is NOT created yet."""
    approval_id = uuid.uuid4().hex[:16]
    db.add(
        Approval(
            id=approval_id,
            action="create_ticket",
            payload_json=json.dumps(
                {"subject": subject, "body": body, "priority": priority},
                ensure_ascii=False,
            ),
            requested_by_role=role,
            status="pending",
        )
    )
    db.commit()
    return {"approval_id": approval_id, "status": "pending",
            "subject": subject, "priority": priority}


def create_ticket(
    db: Session, role: str, subject: str, body: str = "",
    priority: str = "normal", approval_id: str | None = None,
) -> dict:
    """Execute ticket creation only with an approved approval record."""
    if not approval_id:
        raise PermissionError("create_ticket requires human approval")
    approval = db.get(Approval, approval_id)
    if approval is None or approval.action != "create_ticket" or approval.status != "approved":
        raise PermissionError("create_ticket requires an approved approval_id")
    ticket = Ticket(
        requester_role=role, subject=subject, body=body,
        priority=priority, status="open", approved_by=role,
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    return {"ticket_id": ticket.id, "status": ticket.status, "subject": subject}


def decide_approval(db: Session, role: str, approval_id: str, decision: str) -> dict:
    approval = db.get(Approval, approval_id)
    if approval is None:
        return {"error": "approval_not_found"}
    if approval.status != "pending":
        return {"error": "approval_already_decided", "status": approval.status}
    if decision == "reject":
        approval.status = "rejected"
        db.commit()
        return {"approval_id": approval_id, "status": "rejected"}
    approval.status = "approved"
    db.commit()
    payload = json.loads(approval.payload_json or "{}")
    result = create_ticket(
        db, role, payload.get("subject", ""), payload.get("body", ""),
        payload.get("priority", "normal"), approval_id=approval_id,
    )
    approval.result_json = json.dumps(result, ensure_ascii=False)
    db.commit()
    return {"approval_id": approval_id, "status": "approved", **result}

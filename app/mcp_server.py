#!/usr/bin/env python3
"""Minimal MCP-compatible tool server (JSON-RPC 2.0 over stdio).

The `mcp` Python package is not required: this server implements the
core MCP contract used by the demo — `initialize`, `tools/list`, and
`tools/call` — with JSON Schema tool definitions identical to the agent
tools. ACL is enforced with the role from the MCP_ROLE env var
(default: employee); tools cannot bypass collection access, and
create_ticket still requires human approval.

Run:  MCP_ROLE=support python -m app.mcp_server
"""
from __future__ import annotations

import json
import os
import sys

from .agent import tools
from .db import SessionLocal, init_db

TOOLS = [
    {
        "name": "search_documents",
        "description": "Hybrid search over Persian documents the role may read (ACL before retrieval).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 6},
                "collection_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["query"],
        },
    },
    {
        "name": "lookup_record",
        "description": "Look up a synthetic record; restricted records return not_found_or_forbidden.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "record_type": {"type": "string", "enum": ["order", "customer", "ticket", "asset"]},
                "external_ref": {"type": "string"},
            },
            "required": ["record_type", "external_ref"],
        },
    },
    {
        "name": "calculate",
        "description": "Safe arithmetic evaluation (restricted parser, no code execution).",
        "inputSchema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
    {
        "name": "create_ticket",
        "description": "Request ticket creation; returns approval_required until a human approves.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "subject": {"type": "string"},
                "body": {"type": "string", "default": ""},
                "priority": {"type": "string", "enum": ["low", "normal", "high"], "default": "normal"},
            },
            "required": ["subject"],
        },
    },
    {
        "name": "approve_ticket",
        "description": "Human decision on a pending ticket approval.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "approval_id": {"type": "string"},
                "decision": {"type": "string", "enum": ["approve", "reject"]},
            },
            "required": ["approval_id", "decision"],
        },
    },
]


def call_tool(db, role: str, name: str, arguments: dict) -> dict:
    if name == "search_documents":
        results = tools.search_documents(
            db, role, arguments["query"],
            top_k=int(arguments.get("top_k", 6)),
            collections=arguments.get("collection_ids"),
        )
        return {"results": [
            {"chunk_id": r["chunk_id"], "document_title": r["document_title"],
             "collection": r["collection"], "section_title": r["section_title"],
             "page_from": r["page_from"], "score": r.get("rerank_score", r["score"]),
             "text": r["text"][:300]}
            for r in results
        ]}
    if name == "lookup_record":
        return tools.lookup_record(db, role, arguments["record_type"], arguments["external_ref"])
    if name == "calculate":
        return tools.calculate(arguments["expression"])
    if name == "create_ticket":
        approval = tools.request_ticket_approval(
            db, role, arguments["subject"], arguments.get("body", ""),
            arguments.get("priority", "normal"),
        )
        return {**approval, "status": "approval_required"}
    if name == "approve_ticket":
        return tools.decide_approval(db, role, arguments["approval_id"], arguments["decision"])
    return {"error": "unknown_tool", "tool": name}


def handle_request(db, role: str, request: dict) -> dict | None:
    method = request.get("method", "")
    request_id = request.get("id")
    params = request.get("params") or {}
    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "persian-rag-agent", "version": "0.1.0"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        try:
            payload = call_tool(db, role, params.get("name", ""), params.get("arguments") or {})
            result = {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                "isError": "error" in payload,
            }
        except KeyError as exc:
            result = {"content": [{"type": "text", "text": json.dumps(
                {"error": "missing_argument", "argument": str(exc)})}], "isError": True}
    elif method.startswith("notifications/"):
        return None
    else:
        return {"jsonrpc": "2.0", "id": request_id,
                "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def main() -> None:
    role = os.environ.get("MCP_ROLE", "employee")
    init_db()
    db = SessionLocal()
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                continue
            response = handle_request(db, role, request)
            if response is not None:
                sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        db.close()


if __name__ == "__main__":
    main()

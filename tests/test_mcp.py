import json

from app.db import SessionLocal
from app.mcp_server import TOOLS, handle_request


def _call(db, role, name, arguments):
    response = handle_request(db, role, {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    return json.loads(response["result"]["content"][0]["text"])


def test_mcp_contract_tools_list(client):
    db = SessionLocal()
    try:
        response = handle_request(db, "employee",
                                  {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = [t["name"] for t in response["result"]["tools"]]
        assert names == ["search_documents", "lookup_record", "calculate",
                         "create_ticket", "approve_ticket"]
        for tool in TOOLS:
            assert tool["inputSchema"]["type"] == "object"
            assert "required" in tool["inputSchema"]
        init = handle_request(db, "employee",
                              {"jsonrpc": "2.0", "id": 2, "method": "initialize"})
        assert init["result"]["serverInfo"]["name"] == "persian-rag-agent"
    finally:
        db.close()


def test_mcp_search_respects_acl(client):
    db = SessionLocal()
    try:
        payload = _call(db, "employee", "search_documents",
                        {"query": "بودجه سالانه واحدها", "top_k": 6})
        assert all(r["collection"] == "public-internal" for r in payload["results"])
        admin_payload = _call(db, "admin", "search_documents",
                              {"query": "تدوین بودجه سالانه واحدها", "top_k": 6})
        assert any(r["collection"] == "finance-restricted" for r in admin_payload["results"])
    finally:
        db.close()


def test_mcp_record_and_calculate(client):
    db = SessionLocal()
    try:
        assert _call(db, "employee", "lookup_record",
                     {"record_type": "asset", "external_ref": "AST-1001"})["error"] == "not_found_or_forbidden"
        assert _call(db, "admin", "lookup_record",
                     {"record_type": "asset", "external_ref": "AST-1001"})["external_ref"] == "AST-1001"
        assert _call(db, "viewer", "calculate", {"expression": "6*7"})["result"] == 42
        assert "error" in _call(db, "viewer", "calculate", {"expression": "open('/etc/passwd')"})
    finally:
        db.close()


def test_mcp_ticket_approval_flow(client):
    db = SessionLocal()
    try:
        payload = _call(db, "support", "create_ticket", {"subject": "تیکت از MCP"})
        assert payload["status"] == "approval_required"
        approved = _call(db, "support", "approve_ticket",
                         {"approval_id": payload["approval_id"], "decision": "approve"})
        assert approved["ticket_id"] > 0
    finally:
        db.close()

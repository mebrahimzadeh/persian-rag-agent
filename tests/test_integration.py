from tests.conftest import chat_events, done_event, login


def test_health_and_login_roles(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").json()["status"] == "ready"
    headers = login(client, "employee")
    me = client.get("/api/me", headers=headers).json()
    assert me["role"] == "employee"
    assert me["allowed_collections"] == ["public-internal"]
    assert client.post("/api/auth/demo-login", json={"role": "root"}).status_code == 422
    assert client.get("/api/me").status_code == 401


def test_documents_visible_per_role(client):
    employee_docs = client.get("/api/documents", headers=login(client, "employee")).json()["documents"]
    admin_docs = client.get("/api/documents", headers=login(client, "admin")).json()["documents"]
    assert len(employee_docs) == 20
    assert len(admin_docs) == 40
    assert all(d["collection"] == "public-internal" for d in employee_docs)
    assert all(d["chunk_count"] > 0 and d["status"] == "indexed" for d in admin_docs)


def test_chat_answer_with_citation_sse(client):
    events = chat_events(client, login(client, "employee"),
                         "مهلت ثبت درخواست مرخصی سالانه چقدر است؟")
    done = done_event(events)
    assert done["intent"] == "document_qa"
    assert done["grounded"] is True
    assert "[S1]" in done["answer"]
    assert done["citations"], "expected citation cards"
    assert all(c["collection"] == "public-internal" for c in done["citations"])
    assert any(e["type"] == "token" for e in events)
    assert any(e["type"] == "tool_end" and e["tool"] == "search_documents" for e in events)


def test_chat_no_answer_does_not_guess(client):
    done = done_event(chat_events(client, login(client, "employee"),
                                  "شرایط استفاده از مهدکودک سازمانی چیست؟"))
    assert done["grounded"] is False
    assert "در اسناد مجاز پیدا نشد" in done["answer"]
    assert done["citations"] == []


def test_record_lookup_acl(client):
    allowed = done_event(chat_events(client, login(client, "employee"),
                                     "سفارش ORD-1001 چه وضعیتی دارد؟"))
    assert allowed["intent"] == "record_lookup"
    assert "ORD-1001" in allowed["answer"]
    forbidden = done_event(chat_events(client, login(client, "employee"),
                                       "دارایی AST-1001 چه وضعیتی دارد؟"))
    assert "پیدا نشد" in forbidden["answer"]


def test_calculation_tool(client):
    done = done_event(chat_events(client, login(client, "viewer"), "محاسبه کن 12 * 350"))
    assert done["intent"] == "calculation"
    assert "4200" in done["answer"]


def test_ticket_requires_approval_then_created(client):
    headers = login(client, "support")
    events = chat_events(client, headers, "یک تیکت پشتیبانی برای قطعی سرویس ثبت کن")
    approval = next(e for e in events if e["type"] == "approval_required")
    before = client.get("/api/metrics/summary", headers=headers).json()["tickets_created"]
    result = client.post("/api/tools/create-ticket/approve", headers=headers,
                         json={"approval_id": approval["approval_id"], "decision": "approve"})
    assert result.status_code == 200
    assert result.json()["ticket_id"] > 0
    after = client.get("/api/metrics/summary", headers=headers).json()["tickets_created"]
    assert after == before + 1


def test_ticket_rejection_creates_nothing(client):
    headers = login(client, "support")
    events = chat_events(client, headers, "یک تیکت پشتیبانی ثبت کن")
    approval = next(e for e in events if e["type"] == "approval_required")
    before = client.get("/api/metrics/summary", headers=headers).json()["tickets_created"]
    result = client.post("/api/tools/create-ticket/approve", headers=headers,
                         json={"approval_id": approval["approval_id"], "decision": "reject"})
    assert result.json()["status"] == "rejected"
    after = client.get("/api/metrics/summary", headers=headers).json()["tickets_created"]
    assert after == before


def test_upload_txt_document_indexed(client):
    headers = login(client, "admin")
    content = "# راهنمای آزمایشی\n\n## بخش نمونه\n\n" + "این سند آزمایشی درباره روند نمونه است. " * 30
    response = client.post(
        "/api/documents", headers=headers,
        files={"file": ("guide.md", content.encode("utf-8"), "text/markdown")},
        data={"collection": "public-internal"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "indexed"
    assert response.json()["chunk_count"] >= 1


def test_metrics_and_runs_recorded(client):
    headers = login(client, "admin")
    summary = client.get("/api/metrics/summary", headers=headers).json()
    assert summary["total_runs"] > 0
    assert "latency_p95_ms" in summary
    assert "estimated_cost_per_100_queries_usd" in summary
    runs = client.get("/api/runs", headers=headers).json()["runs"]
    assert runs and runs[0]["run_id"]


def test_eval_run_smoke(client):
    headers = login(client, "admin")
    response = client.post("/api/eval/run", headers=headers, json={"mode": "vector"})
    assert response.status_code == 200
    metrics = response.json()["modes"]["vector"]
    assert metrics["questions"] == 80
    assert metrics["acl_leaks"] == 0

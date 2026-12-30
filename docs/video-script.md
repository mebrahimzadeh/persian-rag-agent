# Video Script (2 minutes)

> Record against the local demo (`uvicorn app.main:app --port 8000`).
> All data on screen is synthetic demo data; say so in the intro.

- **0:00–0:15 — Problem & architecture.** "Employees ask Persian
  questions over internal documents; answers must be cited, access
  must be enforced before retrieval, and quality/cost/latency must be
  measurable." Show the architecture diagram in the README.
- **0:15–0:45 — Cited Persian answer.** Role = employee. Ask
  «مهلت ثبت درخواست مرخصی سالانه چقدر است؟» Show the streaming
  answer, `[S1]` citation cards (document / section / page), and the
  tool timeline (`search_documents`).
- **0:45–1:05 — ACL.** Ask «تدوین بودجه سالانه واحدها چگونه انجام
  می‌شود؟» as employee → «در اسناد مجاز پیدا نشد». Switch role to
  admin, ask again → cited answer from `finance-restricted`.
- **1:05–1:25 — No-answer + ticket approval.** Ask an unanswerable
  question (مهدکودک سازمانی), then «یک تیکت پشتیبانی ثبت کن» and
  approve it in the dialog; show the created ticket id.
- **1:25–1:45 — Evaluation.** Open the eval tab, run the 80-question
  golden set, show the vector / hybrid / hybrid+rerank table.
- **1:45–2:00 — Cost & latency.** Open the metrics tab: p50/p95,
  estimated cost per 100 queries, no-answer rate. Close with the
  repository link and the synthetic-data caveat.

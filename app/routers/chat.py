import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ..agent import tools
from ..agent.graph import run_agent
from ..auth import current_user
from ..db import get_db
from ..models import Conversation, Message
from ..schemas import ApprovalDecision, ChatRequest

router = APIRouter(prefix="/api", tags=["chat"])


def _sse(event: dict) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/chat")
def chat(payload: ChatRequest, user: dict = Depends(current_user),
         db: Session = Depends(get_db)):
    conversation_id = payload.conversation_id
    if conversation_id is None:
        conversation = Conversation(user_role=user["role"], title=payload.message[:80])
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
        conversation_id = conversation.id
    db.add(Message(conversation_id=conversation_id, role="user", content=payload.message))
    db.commit()

    result = run_agent(
        db, user["role"], payload.message,
        conversation_id=conversation_id, collections=payload.collection_ids,
    )
    db.add(Message(
        conversation_id=conversation_id, role="assistant", content=result["answer"],
        citations_json=json.dumps(result["citations"], ensure_ascii=False),
        tool_calls_json=json.dumps(result["tool_calls"], ensure_ascii=False),
    ))
    db.commit()

    def stream():
        for event in result["events"]:
            yield _sse(event)
        # Stream the answer in word-sized tokens (mock streaming).
        words = result["answer"].split(" ")
        for i in range(0, len(words), 6):
            yield _sse({"type": "token", "run_id": result["run_id"],
                        "text": " ".join(words[i:i + 6]) + " "})
        yield _sse({
            "type": "done", "run_id": result["run_id"],
            "conversation_id": conversation_id, "intent": result["intent"],
            "answer": result["answer"], "citations": result["citations"],
            "tool_calls": result["tool_calls"], "approval": result["approval"],
            "grounded": result["grounded"],
            "duration_ms": result["duration_ms"],
            "estimated_cost_usd": result["estimated_cost_usd"],
        })

    return StreamingResponse(stream(), media_type="text/event-stream")


@router.get("/conversations")
def list_conversations(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.query(Conversation).order_by(Conversation.id.desc()).limit(50).all()
    return {"conversations": [
        {"id": c.id, "title": c.title, "user_role": c.user_role} for c in rows
    ]}


@router.get("/conversations/{conversation_id}/messages")
def conversation_messages(conversation_id: int, user: dict = Depends(current_user),
                          db: Session = Depends(get_db)):
    if db.get(Conversation, conversation_id) is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    rows = (db.query(Message).filter_by(conversation_id=conversation_id)
            .order_by(Message.id).all())
    return {"messages": [
        {"id": m.id, "role": m.role, "content": m.content,
         "citations": json.loads(m.citations_json or "[]"),
         "tool_calls": json.loads(m.tool_calls_json or "[]")}
        for m in rows
    ]}


@router.post("/tools/create-ticket/approve")
def approve_ticket(payload: ApprovalDecision, user: dict = Depends(current_user),
                   db: Session = Depends(get_db)):
    result = tools.decide_approval(db, user["role"], payload.approval_id, payload.decision)
    if result.get("error") == "approval_not_found":
        raise HTTPException(status_code=404, detail="approval not found")
    return result

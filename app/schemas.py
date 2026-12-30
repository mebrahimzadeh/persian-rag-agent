"""Pydantic request/response schemas."""
from __future__ import annotations

from pydantic import BaseModel, Field


class DemoLoginRequest(BaseModel):
    role: str = Field(pattern="^(admin|support|employee|viewer)$")


class DemoLoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    allowed_collections: list[str]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: int | None = None
    collection_ids: list[str] | None = None


class ApprovalDecision(BaseModel):
    approval_id: str
    decision: str = Field(pattern="^(approve|reject)$")


class EvalRunRequest(BaseModel):
    mode: str = Field(default="hybrid_rerank", pattern="^(vector|hybrid|hybrid_rerank)$")

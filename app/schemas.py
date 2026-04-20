from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    type: Literal["chat"] = "chat"
    session_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    message: str = Field(min_length=1)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime = Field(default_factory=datetime.utcnow)


class RetrievalHit(BaseModel):
    source: str
    title: str
    chunk_id: str
    text: str
    score: float


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolExecution(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    result: Any | None = None
    error: str | None = None


class ActionPlan(BaseModel):
    requires_rag: bool = True
    tool_calls: list[ToolCall] = Field(default_factory=list)


class CustomerProfile(BaseModel):
    user_id: str
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    preferred_time: str | None = None
    notes: str | None = None
    updated_at: str | None = None


class CRMToolArguments(BaseModel):
    action: Literal["get", "upsert", "note"]
    user_id: str
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    preferred_time: str | None = None
    notes: str | None = None


class CalendarToolArguments(BaseModel):
    action: Literal["book", "list"]
    user_id: str
    service_name: str | None = None
    appointment_date: str | None = None
    notes: str | None = None


class CatalogToolArguments(BaseModel):
    query: str
    limit: int = Field(default=5, ge=1, le=10)


class CalculatorToolArguments(BaseModel):
    expression: str


class ToolDefinition(BaseModel):
    name: str
    description: str
    json_schema: dict[str, Any]


class IndexedChunk(BaseModel):
    chunk_id: str
    source: str
    title: str
    text: str


class ReindexResponse(BaseModel):
    status: Literal["ok"]
    chunks_indexed: int


class CalendarEvent(BaseModel):
    appointment_id: int
    user_id: str
    service_name: str
    appointment_date: str
    notes: str | None = None
    status: str

"""API request/response models."""

from pydantic import BaseModel


class ChatRequest(BaseModel):
    thread_id: str
    message: str
    model: str | None = None


class ThreadCreate(BaseModel):
    title: str | None = None


class ThreadResponse(BaseModel):
    thread_id: str
    title: str
    created_at: str
    updated_at: str


class ThreadDetail(ThreadResponse):
    messages: list[dict]

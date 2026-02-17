"""Thread management endpoints."""

import uuid

from fastapi import APIRouter, HTTPException

from eightton_agent.api.models import ThreadCreate
from eightton_agent.store.thread_store import thread_store

router = APIRouter(prefix="/api/chat", tags=["threads"])


@router.get("/threads")
async def list_threads():
    """List all chat threads."""
    threads = await thread_store.list_threads()
    return threads


@router.post("/threads")
async def create_thread(req: ThreadCreate | None = None):
    """Create a new chat thread."""
    thread_id = str(uuid.uuid4())
    title = (req.title if req and req.title else "New conversation")
    thread = await thread_store.create_thread(thread_id, title=title)
    return thread


@router.get("/threads/{thread_id}")
async def get_thread(thread_id: str):
    """Get a thread with its message history."""
    thread = await thread_store.get_thread_with_messages(thread_id)
    if not thread:
        raise HTTPException(404, "Thread not found")
    return thread


@router.delete("/threads/{thread_id}")
async def delete_thread(thread_id: str):
    """Delete a thread and its messages."""
    deleted = await thread_store.delete_thread(thread_id)
    if not deleted:
        raise HTTPException(404, "Thread not found")
    return {"status": "deleted", "thread_id": thread_id}

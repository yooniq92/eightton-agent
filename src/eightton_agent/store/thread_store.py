"""Thread and message persistence with MongoDB."""

from datetime import datetime, timezone

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from eightton_agent.config import settings

_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


async def connect():
    global _client, _db
    _client = AsyncIOMotorClient(settings.mongodb_uri)
    _db = _client[settings.mongodb_database]

    # Create indexes for better query performance
    await _db.threads.create_index("thread_id", unique=True)
    await _db.threads.create_index("updated_at")
    await _db.messages.create_index("thread_id")
    await _db.messages.create_index([("thread_id", 1), ("created_at", 1)])


async def disconnect():
    global _client
    if _client:
        _client.close()
        _client = None


def _get_db() -> AsyncIOMotorDatabase:
    if _db is None:
        raise RuntimeError("Database not connected")
    return _db


class ThreadStore:
    async def create_thread(self, thread_id: str, title: str = "New conversation") -> dict:
        db = _get_db()
        now = datetime.now(timezone.utc).isoformat()
        doc = {
            "thread_id": thread_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
        }
        await db.threads.insert_one(doc)
        doc.pop("_id", None)
        return doc

    async def get_thread(self, thread_id: str) -> dict | None:
        db = _get_db()
        doc = await db.threads.find_one({"thread_id": thread_id}, {"_id": 0})
        return doc

    async def get_thread_with_messages(self, thread_id: str) -> dict | None:
        thread = await self.get_thread(thread_id)
        if not thread:
            return None
        db = _get_db()
        messages = await db.messages.find(
            {"thread_id": thread_id}, {"_id": 0}
        ).sort("created_at", 1).to_list(length=1000)
        thread["messages"] = messages
        return thread

    async def list_threads(self) -> list[dict]:
        db = _get_db()
        cursor = db.threads.find({}, {"_id": 0}).sort("updated_at", -1).limit(50)
        return await cursor.to_list(length=50)

    async def delete_thread(self, thread_id: str) -> bool:
        db = _get_db()
        result = await db.threads.delete_one({"thread_id": thread_id})
        await db.messages.delete_many({"thread_id": thread_id})
        return result.deleted_count > 0

    async def add_message(self, thread_id: str, role: str, content: str) -> dict:
        db = _get_db()
        now = datetime.now(timezone.utc).isoformat()
        doc = {
            "thread_id": thread_id,
            "role": role,
            "content": content,
            "created_at": now,
        }
        await db.messages.insert_one(doc)
        # Update thread timestamp
        await db.threads.update_one(
            {"thread_id": thread_id},
            {"$set": {"updated_at": now}},
        )
        doc.pop("_id", None)
        return doc


thread_store = ThreadStore()

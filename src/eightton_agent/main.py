"""Eightton Agent - FastAPI Application."""

import logging
from contextlib import asynccontextmanager

# --- langchain-core monkeypatch ---
# get_all_basemodel_annotations() has infinite recursion when
# get_origin(cls) returns a non-type (e.g. subscripted generics
# from MCP tool Pydantic schemas). We guard against revisiting the same cls.
import langchain_core.tools.base as _tb

_orig_get_all_basemodel_annotations = _tb.get_all_basemodel_annotations
_RECURSION_GUARD: set = set()


def _safe_get_all_basemodel_annotations(cls, *, default_to_bound=True):
    key = id(cls)
    if key in _RECURSION_GUARD:
        return {}
    _RECURSION_GUARD.add(key)
    try:
        return _orig_get_all_basemodel_annotations(cls, default_to_bound=default_to_bound)
    finally:
        _RECURSION_GUARD.discard(key)


_tb.get_all_basemodel_annotations = _safe_get_all_basemodel_annotations
# --- end monkeypatch ---

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from eightton_agent.config import settings
from eightton_agent.store.thread_store import connect, disconnect
from eightton_agent.tools.mcp_loader import close_mcp_client

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Eightton Agent...")
    await connect()
    logger.info("Connected to MongoDB")
    yield
    logger.info("Shutting down Eightton Agent...")
    await close_mcp_client()
    await disconnect()


def create_app() -> FastAPI:
    from pathlib import Path

    from fastapi.staticfiles import StaticFiles

    from eightton_agent.api.chat import router as chat_router
    from eightton_agent.api.mcp import router as mcp_router
    from eightton_agent.api.threads import router as threads_router

    app = FastAPI(
        title="Eightton Agent",
        version="0.1.0",
        description="Multi-agent orchestration for AI-assisted development",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(chat_router)
    app.include_router(threads_router)
    app.include_router(mcp_router)

    # Serve MCP server icons
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "eightton-agent"}

    @app.get("/")
    async def root():
        return {
            "name": "Eightton Agent",
            "version": "0.1.0",
            "status": "running",
            "endpoints": {
                "chat": "/api/chat/completions",
                "threads": "/api/chat/threads",
            },
        }

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "eightton_agent.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )

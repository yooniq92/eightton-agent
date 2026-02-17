"""SSE queue bridge — shared between chat.py and subagents.py.

Dual mechanism for robustness:
  1. ContextVar (primary) — works if asyncio context is properly propagated
  2. Module-level dict (fallback) — keyed by asyncio.Task id
"""

import asyncio
import contextvars
import logging

logger = logging.getLogger(__name__)

# ── Primary: ContextVar ──────────────────────────────────────────
_sse_queue_var: contextvars.ContextVar[asyncio.Queue | None] = contextvars.ContextVar(
    "_sse_queue_var", default=None
)

# ── Fallback: task-id → queue dict ───────────────────────────────
_task_queue_map: dict[int, asyncio.Queue] = {}


def register_sse_queue(queue: asyncio.Queue) -> None:
    """Register SSE queue via both ContextVar and fallback dict."""
    _sse_queue_var.set(queue)
    task = asyncio.current_task()
    if task:
        _task_queue_map[id(task)] = queue
        logger.info(
            "SSE queue registered: ContextVar + task_map[%d] (task=%s)",
            id(task), task.get_name(),
        )
    else:
        logger.warning("SSE queue registered via ContextVar only (no current task)")


def get_sse_queue() -> asyncio.Queue | None:
    """Get SSE queue: try ContextVar first, then fallback dict."""
    # 1. ContextVar
    q = _sse_queue_var.get(None)
    if q is not None:
        logger.debug("SSE queue found via ContextVar")
        return q

    # 2. Fallback: current task's entry
    task = asyncio.current_task()
    if task:
        q = _task_queue_map.get(id(task))
        if q is not None:
            logger.info("SSE queue found via task_map fallback (task=%s)", task.get_name())
            return q

    # 3. Last resort: if only one queue exists, use it
    if len(_task_queue_map) == 1:
        q = next(iter(_task_queue_map.values()))
        logger.info("SSE queue found via single-queue fallback")
        return q

    logger.warning(
        "SSE queue NOT found: ContextVar=None, task=%s, map_size=%d",
        task.get_name() if task else "None",
        len(_task_queue_map),
    )
    return None


def unregister_sse_queue() -> None:
    """Clean up queue references."""
    _sse_queue_var.set(None)
    task = asyncio.current_task()
    if task:
        removed = _task_queue_map.pop(id(task), None)
        if removed:
            logger.debug("SSE queue unregistered for task %s", task.get_name())

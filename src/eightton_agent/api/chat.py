"""Chat endpoints with SSE streaming.

Architecture: agent execution is DECOUPLED from the SSE connection.
- Agent runs in a background asyncio.Task, pushes events to a Queue.
- SSE generator reads from the Queue and streams to client.
- If SSE disconnects (refresh, network), the agent KEEPS RUNNING.
- /stop explicitly cancels the agent and triggers cleanup.
"""

import asyncio
import json
import logging
import re
import uuid
from collections.abc import AsyncGenerator

from fastapi import APIRouter, HTTPException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sse_starlette.sse import EventSourceResponse

from eightton_agent.agents.callbacks import register_sse_queue, unregister_sse_queue
from eightton_agent.agents.supervisor import get_supervisor
from eightton_agent.api.models import ChatRequest
from eightton_agent.config import AVAILABLE_MODELS, settings
from eightton_agent.store.thread_store import thread_store
from eightton_agent.tools.mcp_loader import (
    MCP_ICONS, get_tool_server, get_mcp_tools_by_name,
    invalidate_server_session,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["chat"])

# ── Per-thread agent run state ──────────────────────────────────
# Each active run: {"task": asyncio.Task, "queue": asyncio.Queue, "cancel": asyncio.Event}
_active_runs: dict[str, dict] = {}

# Per-thread workflow context for rollback
_workflow_contexts: dict[str, dict] = {}

_CLEANUP_STEP_TIMEOUT = 30  # seconds per cleanup step


# ── Checkpoint sanitization ──────────────────────────────────────

def _sanitize_checkpoint(supervisor, thread_id: str) -> bool:
    """Fix orphaned tool_calls in checkpoint by injecting error ToolMessages.

    When an MCP session dies mid-tool-call, the checkpoint may contain
    AIMessages with tool_calls that have no corresponding ToolMessages.
    This causes OpenAI to reject the conversation with a 400 error.

    Returns True if a fix was applied.
    """
    config = {"configurable": {"thread_id": thread_id}}

    try:
        state = supervisor.get_state(config)
        if not state or not state.values:
            return False

        messages = state.values.get("messages", [])
        if not messages:
            return False

        # Collect all tool_call_ids that have ToolMessage responses
        responded_ids = set()
        for msg in messages:
            if isinstance(msg, ToolMessage):
                responded_ids.add(msg.tool_call_id)

        # Find orphaned tool_calls (AIMessage tool_calls without matching ToolMessages)
        orphaned_ids = []
        for msg in messages:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                    if tc_id and tc_id not in responded_ids:
                        orphaned_ids.append(tc_id)

        if not orphaned_ids:
            return False

        logger.warning(
            f"Found {len(orphaned_ids)} orphaned tool_call(s) in thread {thread_id}"
        )

        # Inject synthetic error ToolMessages
        fix_messages = [
            ToolMessage(
                content="[에러] 이전 도구 호출이 중단되었습니다. 결과를 사용할 수 없습니다.",
                tool_call_id=tc_id,
            )
            for tc_id in orphaned_ids
        ]

        try:
            supervisor.update_state(config, {"messages": fix_messages}, as_node="tools")
        except Exception:
            # Fallback: try without as_node
            supervisor.update_state(config, {"messages": fix_messages})

        logger.info(
            f"Injected {len(fix_messages)} synthetic ToolMessage(s) for thread {thread_id}"
        )
        return True

    except Exception as e:
        logger.warning(f"Checkpoint sanitization failed for {thread_id}: {e}")
        return False


def _clear_thread_checkpoint(thread_id: str) -> None:
    """Delete all checkpoint data for a thread. Last resort for corrupted state."""
    try:
        from eightton_agent.agents.supervisor import _mongo_client as mc
        if mc is not None:
            client = mc
        else:
            from pymongo import MongoClient
            client = MongoClient(settings.mongodb_uri)

        db = client[settings.mongodb_database]
        r1 = db.checkpoints.delete_many({"thread_id": thread_id})
        r2 = db.checkpoint_writes.delete_many({"thread_id": thread_id})
        logger.info(
            f"Cleared checkpoint for {thread_id}: "
            f"{r1.deleted_count} checkpoints, {r2.deleted_count} writes"
        )
    except Exception as e:
        logger.warning(f"Failed to clear checkpoint for {thread_id}: {e}")


# ── Workflow context tracking ────────────────────────────────────

def _get_workflow_ctx(thread_id: str) -> dict:
    if thread_id not in _workflow_contexts:
        _workflow_contexts[thread_id] = {
            "in_progress_subtasks": [],
            "feature_branch": None,
        }
    return _workflow_contexts[thread_id]


def _track_tool_event(thread_id: str, tool_name: str, tool_input: dict) -> None:
    ctx = _get_workflow_ctx(thread_id)

    if "patch_issues" in tool_name and "subtasks" in tool_name:
        status = tool_input.get("status") if isinstance(tool_input, dict) else None
        if status in ("in_progress", "completed"):
            subtask_entry = {
                "owner": tool_input.get("owner", ""),
                "repo": tool_input.get("repo", ""),
                "number": tool_input.get("number", ""),
                "subtask_id": tool_input.get("subtask_id", ""),
                "status": status,
            }
            existing_ids = {s["subtask_id"] for s in ctx["in_progress_subtasks"]}
            if subtask_entry["subtask_id"] not in existing_ids:
                ctx["in_progress_subtasks"].append(subtask_entry)
            else:
                # Update status for existing entry
                for s in ctx["in_progress_subtasks"]:
                    if s["subtask_id"] == subtask_entry["subtask_id"]:
                        s["status"] = status
                        break

    if tool_name == "Bash" and isinstance(tool_input, dict):
        match = re.search(r"checkout\s+-b\s+(feature/\S+)", tool_input.get("command", ""))
        if match:
            ctx["feature_branch"] = match.group(1)


# ── Cleanup helpers ──────────────────────────────────────────────

async def _rollback_subtasks(thread_id: str) -> None:
    ctx = _workflow_contexts.get(thread_id)
    if not ctx or not ctx["in_progress_subtasks"]:
        return

    eightton_tools = get_mcp_tools_by_name("eightton")
    patch_tool = eightton_tools.get("patch_issues_owner_repo_number_subtasks_subtask_id")
    if not patch_tool:
        logger.warning("Rollback: patch subtask tool not found")
        return

    for subtask in list(ctx["in_progress_subtasks"]):
        try:
            await asyncio.wait_for(
                patch_tool.ainvoke({
                    "owner": subtask["owner"],
                    "repo": subtask["repo"],
                    "number": subtask["number"],
                    "subtask_id": subtask["subtask_id"],
                    "status": "pending",
                }),
                timeout=_CLEANUP_STEP_TIMEOUT,
            )
            logger.info(f"Rolled back subtask {subtask['subtask_id']} to pending")
        except Exception as e:
            logger.warning(f"Failed to rollback subtask {subtask['subtask_id']}: {e}")

    ctx["in_progress_subtasks"].clear()


def _parse_mcp_tool_result(result) -> object | None:
    import ast

    if result is None:
        return None

    text = None
    if hasattr(result, "content"):
        content = result.content
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    break

    if text is None and isinstance(result, list):
        for block in result:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                break

    if text is None:
        text = str(result)

    for prefix in ("result: ", "result:"):
        idx = text.find(prefix)
        if idx != -1:
            data_str = text[idx + len(prefix):].strip()
            try:
                return ast.literal_eval(data_str)
            except (ValueError, SyntaxError):
                pass

    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass

    return None


async def _close_eightton_sessions(thread_id: str) -> None:
    """Close eightton work sessions for the current thread."""
    try:
        eightton_tools = get_mcp_tools_by_name("eightton")
        get_active = eightton_tools.get("get_active_session")
        complete_session = eightton_tools.get("end_work_session")

        if get_active and complete_session:
            result = await asyncio.wait_for(
                get_active.ainvoke({}), timeout=_CLEANUP_STEP_TIMEOUT,
            )
            if result:
                parsed = _parse_mcp_tool_result(result)
                if parsed is None:
                    logger.warning(f"Session cleanup: could not parse result: {str(result)[:200]}")
                    return

                # Handle single session response
                session = parsed if isinstance(parsed, dict) else None
                if session:
                    session_id = session.get("id") or session.get("session_id")
                    if session_id:
                        try:
                            await asyncio.wait_for(
                                complete_session.ainvoke({
                                    "session_id": session_id,
                                    "summary": "Auto-closed: agent execution cancelled",
                                }),
                                timeout=_CLEANUP_STEP_TIMEOUT,
                            )
                            logger.info(f"Closed active session: {session_id}")
                        except Exception as e:
                            logger.warning(f"Failed to close session {session_id}: {e}")
    except Exception as e:
        logger.warning(f"Session cleanup failed: {e}")


async def _cleanup_git_branch(thread_id: str) -> None:
    ctx = _workflow_contexts.get(thread_id)
    if not ctx or not ctx["feature_branch"]:
        return

    branch = ctx["feature_branch"]
    claude_tools = get_mcp_tools_by_name("claude-code")
    bash_tool = claude_tools.get("Bash")
    if not bash_tool:
        logger.warning("Git cleanup: Bash tool not found in claude-code")
        return

    try:
        await asyncio.wait_for(
            bash_tool.ainvoke({"command": "git checkout develop"}),
            timeout=_CLEANUP_STEP_TIMEOUT,
        )
        await asyncio.wait_for(
            bash_tool.ainvoke({"command": f"git branch -D {branch}"}),
            timeout=_CLEANUP_STEP_TIMEOUT,
        )
        logger.info(f"Cleaned up feature branch: {branch}")
        ctx["feature_branch"] = None
    except Exception as e:
        logger.warning(f"Git branch cleanup failed: {e}")


async def _cleanup_on_cancel(thread_id: str) -> None:
    """Full cleanup on explicit cancellation (/stop).

    Order:
    1. Rollback in_progress subtasks → pending
    2. Close eightton work sessions
    3. Git branch cleanup
    4. Invalidate claude-code session
    5. Clear workflow context
    """
    try:
        await _rollback_subtasks(thread_id)
    except BaseException as e:
        logger.warning(f"Subtask rollback failed: {type(e).__name__}: {e}")

    try:
        await _close_eightton_sessions(thread_id)
    except BaseException as e:
        logger.warning(f"Eightton session cleanup failed: {type(e).__name__}: {e}")

    try:
        await _cleanup_git_branch(thread_id)
    except BaseException as e:
        logger.warning(f"Git cleanup failed: {type(e).__name__}: {e}")

    try:
        invalidate_server_session("claude-code")
    except Exception as e:
        logger.warning(f"Claude Code invalidation failed: {e}")

    _workflow_contexts.pop(thread_id, None)


# ── Agent event generation ───────────────────────────────────────

SUBAGENT_TOOLS = {
    "eightton_agent", "persona_agent", "policy_agent",
    "pitcrew_agent", "monitor_agent", "claude-code_agent",
}


async def _stream_agent(
    supervisor, thread_id: str, message: str, cancel_event: asyncio.Event
) -> AsyncGenerator[dict, None]:
    """Stream agent execution as SSE event dicts."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.recursion_limit}
    inputs = {"messages": [HumanMessage(content=message)]}

    # Pre-flight: fix orphaned tool_calls from previous interrupted runs
    _sanitize_checkpoint(supervisor, thread_id)

    has_tokens = False
    current_agent: str | None = None

    try:
        async for event in supervisor.astream_events(
            inputs, config=config, version="v2"
        ):
            if cancel_event.is_set():
                logger.info(f"Agent cancelled for thread {thread_id}")
                yield _sse_event("stopped", {"thread_id": thread_id})
                return

            kind = event.get("event", "")

            if kind == "on_tool_start":
                tool_name = event.get("name", "")
                if tool_name in SUBAGENT_TOOLS:
                    server = get_tool_server(tool_name)
                    yield _sse_event("agent_start", {
                        "agent": tool_name, "server": server,
                        "icon": MCP_ICONS.get(server, ""),
                    })
                    current_agent = tool_name
                elif current_agent == "claude-code_agent":
                    # Skip nested tool events from claude-code subagent —
                    # _stream_subagent_events() handles these directly via queue
                    _track_tool_event(thread_id, tool_name, event.get("data", {}).get("input", {}))
                else:
                    server = get_tool_server(tool_name)
                    raw_input = event.get("data", {}).get("input", {})
                    # Strip LangGraph internal runtime from tool input
                    tool_input = {
                        k: v for k, v in raw_input.items() if k != "runtime"
                    } if isinstance(raw_input, dict) else raw_input
                    _track_tool_event(thread_id, tool_name, tool_input)
                    yield _sse_event("tool_start", {
                        "tool_name": tool_name, "tool_input": tool_input,
                        "server": server, "icon": MCP_ICONS.get(server, ""),
                        "parent_agent": current_agent,
                    })

            elif kind == "on_tool_end":
                tool_name = event.get("name", "")
                if tool_name in SUBAGENT_TOOLS:
                    server = get_tool_server(tool_name)
                    # Detect agent-level error from subagent result
                    output = event.get("data", {}).get("output", "")
                    out_str = str(output)
                    agent_error = out_str.lstrip().startswith("[에러]") or "에러" in out_str[:100]
                    yield _sse_event("agent_end", {
                        "agent": tool_name, "server": server,
                        "icon": MCP_ICONS.get(server, ""),
                        "error": agent_error,
                    })
                    current_agent = None
                elif current_agent == "claude-code_agent":
                    # Skip nested tool events from claude-code subagent
                    pass
                else:
                    server = get_tool_server(tool_name)
                    output = event.get("data", {}).get("output", "")
                    parsed = _parse_mcp_tool_result(output)
                    tool_output = parsed if parsed is not None else _truncate(str(output))
                    # Detect tool error from output
                    out_check = str(output)[:300]
                    tool_error = (
                        out_check.lstrip().startswith(("Error", "[에러]", "Traceback"))
                        or any(p in out_check.lower() for p in ["toolexception", "exit code"])
                    )
                    yield _sse_event("tool_end", {
                        "tool_name": tool_name,
                        "tool_output": tool_output,
                        "server": server, "icon": MCP_ICONS.get(server, ""),
                        "parent_agent": current_agent,
                        "error": tool_error,
                    })

            elif kind == "on_chat_model_stream":
                parent_ids = event.get("parent_ids", [])
                if len(parent_ids) > 3:
                    continue

                chunk = event.get("data", {}).get("chunk", None)
                if chunk and hasattr(chunk, "content"):
                    token = chunk.content
                    if isinstance(token, str) and token:
                        has_tokens = True
                        yield _sse_event("token", {"content": token})
                    elif isinstance(token, list):
                        for block in token:
                            if isinstance(block, dict) and block.get("type") == "text":
                                has_tokens = True
                                yield _sse_event("token", {"content": block["text"]})

            elif kind == "on_chat_model_end" and not has_tokens:
                parent_ids = event.get("parent_ids", [])
                if len(parent_ids) > 3:
                    continue
                output = event.get("data", {}).get("output", None)
                if output and isinstance(output, AIMessage) and output.content and not output.tool_calls:
                    content = output.content
                    if isinstance(content, str):
                        yield _sse_event("token", {"content": content})
                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "text":
                                yield _sse_event("token", {"content": block["text"]})

        yield _sse_event("done", {"thread_id": thread_id})

    except asyncio.CancelledError:
        logger.info(f"Agent task cancelled for thread {thread_id}")
        yield _sse_event("stopped", {"thread_id": thread_id})
    except Exception as e:
        error_msg = str(e)
        # Handle corrupted checkpoint (orphaned tool_calls)
        if "tool_call_id" in error_msg or "tool_calls" in error_msg:
            logger.warning(
                f"Tool call consistency error for {thread_id}, clearing checkpoint"
            )
            _clear_thread_checkpoint(thread_id)
            yield _sse_event("error", {
                "message": "대화 기록 오류가 발생하여 초기화했습니다. 다시 시도해주세요."
            })
        else:
            logger.exception("Agent stream error")
            yield _sse_event("error", {"message": error_msg})


def _sse_event(event: str, data: dict) -> dict:
    return {"event": event, "data": json.dumps(data, ensure_ascii=False, default=str)}


def _truncate(content, max_len=2000) -> str:
    s = str(content)
    return s[:max_len] + "..." if len(s) > max_len else s


# ── Background agent runner ─────────────────────────────────────

_SENTINEL = None  # queue sentinel for "agent finished"


async def _run_agent_bg(
    thread_id: str, supervisor, message: str,
    cancel_event: asyncio.Event, queue: asyncio.Queue,
) -> None:
    """Run agent in background task. Push events to queue.

    This task lives independently of SSE connections.
    It only stops on: normal completion, cancel_event, or task.cancel().
    """
    full_response = ""
    register_sse_queue(queue)
    try:
        async for event in _stream_agent(supervisor, thread_id, message, cancel_event):
            if event["event"] == "token":
                data = json.loads(event["data"])
                full_response += data.get("content", "")
            await queue.put(event)

        if full_response:
            await thread_store.add_message(thread_id, "assistant", full_response)

    except asyncio.CancelledError:
        logger.info(f"Background agent cancelled for thread {thread_id}")
        try:
            await queue.put(_sse_event("stopped", {"thread_id": thread_id}))
        except Exception:
            pass

    except Exception as e:
        logger.exception(f"Background agent error for thread {thread_id}")
        try:
            await queue.put(_sse_event("error", {"message": str(e)}))
        except Exception:
            pass

    finally:
        # Unregister SSE queue
        unregister_sse_queue()

        # Cleanup runs when agent was explicitly stopped (cancel_event set by /stop)
        # NOT on normal completion — the supervisor handles session lifecycle.
        if cancel_event.is_set():
            logger.info(f"Running cleanup for cancelled thread {thread_id}")
            try:
                await _cleanup_on_cancel(thread_id)
            except BaseException as e:
                logger.warning(f"Cleanup failed: {type(e).__name__}: {e}")

        try:
            await queue.put(_SENTINEL)
        except Exception:
            pass
        # Only pop if this run is still the active one (prevents race with new runs)
        current = _active_runs.get(thread_id)
        if current and current.get("cancel") is cancel_event:
            _active_runs.pop(thread_id, None)
        logger.info(f"Background agent finished for thread {thread_id}")


# ── Endpoints ────────────────────────────────────────────────────

@router.post("/completions")
async def chat_completions(req: ChatRequest):
    """Chat with the Eightton agent (SSE streaming).

    Agent execution is decoupled from the SSE connection:
    - Agent runs in a background task, events go to a queue
    - SSE generator reads from the queue
    - Browser refresh/disconnect: agent keeps running
    - /stop: agent is cancelled with cleanup
    """
    if not req.message.strip():
        raise HTTPException(400, "message is required")

    # Cancel existing agent run for this thread (e.g. user sends new message)
    old_run = _active_runs.pop(req.thread_id, None)
    if old_run:
        old_run["cancel"].set()
        old_run["task"].cancel()
        _workflow_contexts.pop(req.thread_id, None)
        logger.info(f"Cancelled previous agent run for thread {req.thread_id}")

    # Ensure thread exists
    thread = await thread_store.get_thread(req.thread_id)
    if not thread:
        await thread_store.create_thread(req.thread_id, title=req.message[:50])

    await thread_store.add_message(req.thread_id, "user", req.message)

    supervisor = await get_supervisor(req.model)
    cancel_event = asyncio.Event()
    queue: asyncio.Queue = asyncio.Queue()

    # Start agent in background — independent of SSE lifetime
    agent_task = asyncio.create_task(
        _run_agent_bg(req.thread_id, supervisor, req.message, cancel_event, queue)
    )
    run_id = str(uuid.uuid4())
    _active_runs[req.thread_id] = {
        "task": agent_task, "queue": queue, "cancel": cancel_event, "run_id": run_id,
    }

    async def event_generator():
        """Read events from queue. SSE disconnect just stops reading."""
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    # No event for 15s — send heartbeat so frontend knows agent is alive
                    yield _sse_event("heartbeat", {"status": "processing"})
                    continue

                if event is _SENTINEL:
                    break
                yield event
        except (asyncio.CancelledError, GeneratorExit):
            # SSE disconnected — agent keeps running in background.
            logger.info(f"SSE reader disconnected for thread {req.thread_id} (agent continues)")

    return EventSourceResponse(event_generator(), ping=5)


@router.post("/stop")
async def stop_chat(req: dict):
    """Stop an active agent execution for a thread."""
    thread_id = req.get("thread_id")
    if not thread_id:
        raise HTTPException(400, "thread_id is required")

    run = _active_runs.pop(thread_id, None)
    if run:
        run["cancel"].set()
        run["task"].cancel()
        # Wait for agent task to finish cleanup
        try:
            await asyncio.wait_for(run["task"], timeout=60)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass
        logger.info(f"Stop completed for thread {thread_id}")
        return {"status": "stopped", "thread_id": thread_id}

    return {"status": "not_found", "thread_id": thread_id}


@router.post("/rollback")
async def rollback_workflow(req: dict):
    """Rollback workflow: revert subtasks to pending and delete feature branch."""
    thread_id = req.get("thread_id")
    if not thread_id:
        raise HTTPException(400, "thread_id is required")

    ctx = _workflow_contexts.get(thread_id)
    if not ctx:
        raise HTTPException(404, "No workflow context for this thread")

    if thread_id in _active_runs:
        raise HTTPException(409, "Agent is running. Stop first.")

    results: dict = {"subtasks_rolled_back": [], "branch_deleted": None}

    # 1. Rollback subtasks → pending
    eightton_tools = get_mcp_tools_by_name("eightton")
    patch_tool = eightton_tools.get("patch_issues_owner_repo_number_subtasks_subtask_id")
    if patch_tool:
        for st in list(ctx["in_progress_subtasks"]):
            try:
                await asyncio.wait_for(
                    patch_tool.ainvoke({
                        "owner": st["owner"],
                        "repo": st["repo"],
                        "number": st["number"],
                        "subtask_id": st["subtask_id"],
                        "status": "pending",
                    }),
                    timeout=_CLEANUP_STEP_TIMEOUT,
                )
                results["subtasks_rolled_back"].append(st["subtask_id"])
            except Exception as e:
                logger.warning(f"Rollback subtask {st['subtask_id']} failed: {e}")

    # 2. Git → checkout develop + delete feature branch
    if ctx.get("feature_branch"):
        claude_tools = get_mcp_tools_by_name("claude-code")
        bash_tool = claude_tools.get("Bash")
        if bash_tool:
            try:
                await asyncio.wait_for(
                    bash_tool.ainvoke({"command": "git checkout develop"}),
                    timeout=_CLEANUP_STEP_TIMEOUT,
                )
                await asyncio.wait_for(
                    bash_tool.ainvoke({"command": f"git branch -D {ctx['feature_branch']}"}),
                    timeout=_CLEANUP_STEP_TIMEOUT,
                )
                results["branch_deleted"] = ctx["feature_branch"]
            except Exception as e:
                logger.warning(f"Git rollback failed: {e}")

    _workflow_contexts.pop(thread_id, None)
    return {"status": "ok", "results": results}


@router.get("/models")
async def list_models():
    """List available LLM models."""
    return AVAILABLE_MODELS

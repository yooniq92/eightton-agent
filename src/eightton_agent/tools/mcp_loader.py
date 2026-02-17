"""Load tools from eightton MCP servers via Streamable HTTP."""

import logging
from collections.abc import Callable
from contextlib import AsyncExitStack

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from eightton_agent.config import settings

logger = logging.getLogger(__name__)


def _build_connections() -> dict[str, dict]:
    """Build MCP connections from settings."""
    connections = {}

    for name, url in {
        "eightton": settings.mcp_eightton_url,
        "persona": settings.mcp_persona_url,
        "policy": settings.mcp_policy_url,
        "pitcrew": settings.mcp_pitcrew_url,
        "monitor": settings.mcp_monitor_url,
    }.items():
        if url:
            connections[name] = {
                "transport": "streamable_http",
                "url": url,
            }
            logger.info(f"MCP connection: {name} → {url}")

    # Claude Code (in aiops-app namespace)
    if settings.mcp_claude_code_url:
        connections["claude-code"] = {
            "transport": "streamable_http",
            "url": settings.mcp_claude_code_url,
        }
        logger.info(f"MCP connection: claude-code → {settings.mcp_claude_code_url}")

    return connections


_client: MultiServerMCPClient | None = None

# Per-server exit stacks (server_name → AsyncExitStack)
_exit_stacks: dict[str, AsyncExitStack] = {}

# Callbacks invoked after a server session is reset
_reset_callbacks: list[Callable[[], None]] = []


async def get_mcp_client() -> MultiServerMCPClient:
    """Get or create the MCP client."""
    global _client
    if _client is None:
        connections = _build_connections()
        _client = MultiServerMCPClient(connections)
        logger.info("MCP client created")
    return _client


def register_reset_callback(callback: Callable[[], None]) -> None:
    """Register a callback to be invoked after any server session is reset.

    Used by supervisor to invalidate its cache when tools change.
    """
    _reset_callbacks.append(callback)


async def _open_server_session(client: MultiServerMCPClient, server_name: str) -> list:
    """Open a persistent session for a single server and load its tools.

    Returns the list of unique tools for the server.
    """
    stack = AsyncExitStack()
    try:
        session = await stack.enter_async_context(
            client.session(server_name)
        )
        logger.info(f"MCP [{server_name}]: persistent session created")

        server_tools = await load_mcp_tools(session, server_name=server_name)

        # Deduplicate tools by name and enable error handling
        # handle_tool_error=True prevents ToolException from killing
        # astream_events() — errors are returned to the LLM for retry
        seen: set[str] = set()
        unique_tools = []
        for t in server_tools:
            if t.name not in seen:
                seen.add(t.name)
                t.handle_tool_error = True
                unique_tools.append(t)

        _exit_stacks[server_name] = stack
        logger.info(f"MCP [{server_name}]: {len(unique_tools)} tools loaded")
        return unique_tools
    except Exception as e:
        # Close the stack if we failed mid-way
        try:
            await stack.aclose()
        except Exception:
            pass
        logger.warning(f"MCP [{server_name}]: failed to load tools: {e}")
        return []


async def load_tools_by_server() -> dict[str, list]:
    """Load tools grouped by MCP server name with persistent sessions.

    Creates a long-lived session per server so tool calls reuse
    the same connection instead of spawning a new process each time.
    """
    client = await get_mcp_client()

    # Close any existing sessions to prevent leaks on re-invocation
    for name, stack in list(_exit_stacks.items()):
        try:
            await stack.aclose()
        except Exception as e:
            logger.warning(f"MCP [{name}]: error closing old session: {e}")
    _exit_stacks.clear()

    global _tool_server_map, _tools_by_server
    _tool_server_map = {}
    _tools_by_server = {}

    grouped: dict[str, list] = {}

    for server_name in client.connections.keys():
        unique_tools = await _open_server_session(client, server_name)
        if unique_tools:
            grouped[server_name] = unique_tools
            _tools_by_server[server_name] = unique_tools
            for t in unique_tools:
                _tool_server_map[t.name] = server_name

    return grouped


# tool_name → server_name mapping (built after loading tools)
_tool_server_map: dict[str, str] = {}


def get_tool_server(tool_name: str) -> str:
    """Get the MCP server name for a given tool."""
    # Check subagent tool names (e.g. "eightton_agent" → "eightton")
    if tool_name.endswith("_agent"):
        server = tool_name.removesuffix("_agent")
        if server in ("eightton", "persona", "policy", "pitcrew", "monitor", "claude-code"):
            return server

    return _tool_server_map.get(tool_name, "unknown")


# Icon paths for each MCP server
MCP_ICONS = {
    "eightton": "/static/mcp/eightton.png",
    "persona": "/static/mcp/persona.jpg",
    "policy": "/static/mcp/policy.png",
    "pitcrew": "/static/mcp/pitcrew.png",
    "monitor": "/static/mcp/monitor.png",
    "claude-code": "/static/mcp/claude.png",
}


_tools_by_server: dict[str, list] = {}


def get_mcp_tools_by_name(server_name: str) -> dict[str, object]:
    """Get MCP tools for a server as a name→tool dict."""
    tools = _tools_by_server.get(server_name, [])
    return {t.name: t for t in tools}


async def reset_server_session(server_name: str) -> None:
    """Kill and reconnect a single MCP server session.

    Only the specified server's session is closed and re-opened.
    Other servers remain untouched.

    Note: aclose() on the old exit stack may fail with anyio cancel scope
    errors when called from a different asyncio task than the one that
    created the session. In that case we abandon the old stack (it will
    be GC'd) and just open a fresh session.
    """
    global _tools_by_server, _tool_server_map

    client = await get_mcp_client()

    if server_name not in client.connections:
        logger.warning(f"reset_server_session: unknown server '{server_name}'")
        return

    # 1) Close only this server's exit stack (best-effort)
    old_stack = _exit_stacks.pop(server_name, None)
    if old_stack is not None:
        try:
            await old_stack.aclose()
            logger.info(f"MCP [{server_name}]: session closed for reset")
        except RuntimeError as e:
            # anyio cancel scope error — can't close from different task
            # Abandon the stack; GC will clean up the underlying connection
            logger.info(f"MCP [{server_name}]: abandoned old session (cancel scope issue): {e}")
        except Exception as e:
            logger.warning(f"MCP [{server_name}]: error closing session: {e}")

    # 2) Remove old tool mappings for this server
    old_tools = _tools_by_server.pop(server_name, [])
    for t in old_tools:
        _tool_server_map.pop(t.name, None)

    # 3) Re-open session for this server only
    new_tools = await _open_server_session(client, server_name)
    if new_tools:
        _tools_by_server[server_name] = new_tools
        for t in new_tools:
            _tool_server_map[t.name] = server_name

    # 4) Notify subscribers (e.g. supervisor cache invalidation)
    for cb in _reset_callbacks:
        try:
            cb()
        except Exception as e:
            logger.warning(f"Reset callback error: {e}")


def invalidate_server_session(server_name: str) -> None:
    """Mark a server session as stale WITHOUT closing or reopening it.

    Use this instead of reset_server_session() when running inside an
    anyio cancel scope (e.g. SSE cleanup) where opening new connections
    would be immediately cancelled.

    The old exit stack is abandoned (GC will clean it up).
    The supervisor cache is cleared so the next request triggers
    load_tools_by_server() which rebuilds everything properly.
    """
    global _tools_by_server, _tool_server_map

    # 1) Abandon the exit stack (don't try to aclose — cancel scope issue)
    _exit_stacks.pop(server_name, None)

    # 2) Remove tool mappings
    old_tools = _tools_by_server.pop(server_name, [])
    for t in old_tools:
        _tool_server_map.pop(t.name, None)

    logger.info(f"MCP [{server_name}]: session invalidated (deferred rebuild)")

    # 3) Notify subscribers (clears supervisor cache)
    for cb in _reset_callbacks:
        try:
            cb()
        except Exception as e:
            logger.warning(f"Reset callback error: {e}")


def invalidate_all_sessions() -> None:
    """Invalidate ALL server sessions without closing them.

    Same as invalidate_server_session but for all servers at once.
    Used during SSE cleanup when we can't safely close connections.
    """
    global _tools_by_server, _tool_server_map

    for server_name in list(_exit_stacks.keys()):
        _exit_stacks.pop(server_name, None)

    _tools_by_server.clear()
    _tool_server_map.clear()

    logger.info("MCP: all sessions invalidated (deferred rebuild)")

    for cb in _reset_callbacks:
        try:
            cb()
        except Exception as e:
            logger.warning(f"Reset callback error: {e}")


async def close_mcp_client():
    """Close all persistent sessions and the MCP client."""
    global _client, _exit_stacks
    for server_name, stack in list(_exit_stacks.items()):
        try:
            await stack.aclose()
            logger.info(f"MCP [{server_name}]: session closed")
        except Exception as e:
            logger.warning(f"MCP [{server_name}]: error closing session: {e}")
    _exit_stacks.clear()
    if _client is not None:
        _client = None
        logger.info("MCP client closed")

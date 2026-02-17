"""MCP server list endpoint for frontend."""

from eightton_agent.config import settings

from fastapi import APIRouter

router = APIRouter(prefix="/api/mcp", tags=["mcp"])

MCP_SERVERS = [
    {
        "id": "eightton",
        "name": "Eightton",
        "description": "프로젝트 관리 (이슈, subtask, 세션, push/PR)",
        "icon": "/static/mcp/eightton.png",
        "tools_prefix": "eightton",
    },
    {
        "id": "persona",
        "name": "Persona",
        "description": "리뷰 학습 & RAG (리뷰 기록, 유사 리뷰 검색, 개발 규칙)",
        "icon": "/static/mcp/persona.jpg",
        "tools_prefix": "persona",
    },
    {
        "id": "policy",
        "name": "Policy Gateway",
        "description": "정책 검증 (코드 정책 체크, 게이트 상태)",
        "icon": "/static/mcp/policy.png",
        "tools_prefix": "policy",
    },
    {
        "id": "pitcrew",
        "name": "Pit Crew",
        "description": "테스트 실행 (pytest on feature branches)",
        "icon": "/static/mcp/pitcrew.png",
        "tools_prefix": "pitcrew",
    },
    {
        "id": "monitor",
        "name": "Monitor",
        "description": "실시간 모니터링 (이벤트, 알림)",
        "icon": "/static/mcp/monitor.png",
        "tools_prefix": "monitor",
    },
    {
        "id": "claude-code",
        "name": "Claude Code",
        "description": "코드 작업 (파일 읽기/쓰기/편집, bash, git)",
        "icon": "/static/mcp/claude.png",
        "tools_prefix": "claude-code",
    },
]


def _is_connected(server_id: str) -> bool:
    """Check if a server URL is configured."""
    url_map = {
        "eightton": settings.mcp_eightton_url,
        "persona": settings.mcp_persona_url,
        "policy": settings.mcp_policy_url,
        "pitcrew": settings.mcp_pitcrew_url,
        "monitor": settings.mcp_monitor_url,
        "claude-code": settings.mcp_claude_code_url,
    }
    return bool(url_map.get(server_id))


@router.get("/servers")
async def list_mcp_servers():
    """List all MCP servers with connection status."""
    servers = []
    for s in MCP_SERVERS:
        servers.append({
            **s,
            "connected": _is_connected(s["id"]),
        })
    return {"servers": servers}

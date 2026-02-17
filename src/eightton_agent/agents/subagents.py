"""Subagent definitions - each domain gets its own agent with MCP tools."""

import asyncio
import json
import logging
import re

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool

from eightton_agent.agents.callbacks import get_sse_queue
from eightton_agent.config import settings
from eightton_agent.tools.mcp_loader import MCP_ICONS

logger = logging.getLogger(__name__)

_ERROR_RULES = (
    "\n\n## 에러 처리 규칙 (필수)\n"
    "- 도구 호출 결과에 'Error', '400', '401', '403', '404', '500' 등이 포함되면 **반드시 에러로 인식**한다.\n"
    "- 에러가 발생하면 절대 '완료되었습니다'라고 답하지 마라. 에러 내용을 정확히 전달한다.\n"
    "- 에러 응답 형식: '[에러] {에러 내용}. {원인 분석 및 제안}'\n"
)

_SUBTASK_RULES = (
    "\n\n## Subtask 규칙\n"
    "- subtask_id는 이슈 상세 조회(get_issues_owner_repo_number)에서 확인한 실제 ID를 사용한다.\n"
    "- subtask 제목이나 설명을 ID로 사용하지 않는다.\n"
    "- subtask를 업데이트하기 전에 반드시 이슈를 먼저 조회하여 정확한 subtask_id를 확인한다.\n"
)

_GIT_RULES = (
    "\n\n## Git 워크플로우 규칙 (필수)\n"
    "- PR 생성(create_pull_request) 전에 반드시 push가 완료되어야 한다.\n"
    "- 순서: create_git_push_request → 사용자 승인 → push 완료 확인 → create_pull_request\n"
    "- push 없이 PR을 생성하면 remote에 브랜치가 없어 400 에러가 발생한다.\n"
    "- push 요청 후 사용자 승인을 기다려야 한다. 자동으로 push하지 않는다.\n"
    "- **session_id는 supervisor가 request에 전달한 실제 값만 사용한다.** 임의로 만들지 않는다.\n"
    "- session_id가 request에 없으면 '[에러] session_id가 전달되지 않았습니다'라고 응답한다.\n"
)

SUBAGENT_PROMPTS = {
    "eightton": (
        "You are the Eightton Backend Agent. "
        "You manage GitHub issues (list, create, update, subtasks), "
        "work sessions (start, log changes, commits, complete), "
        "and git operations with HITL approval (push requests, PRs). "
        "한국어로 간결하게 응답한다."
        + _SUBTASK_RULES
        + _GIT_RULES
        + _ERROR_RULES
    ),
    "persona": (
        "You are the Persona Agent. "
        "You manage the review learning system: recording code review decisions, "
        "searching for similar past reviews using RAG, and managing development rules. "
        "한국어로 간결하게 응답한다."
        + _ERROR_RULES
    ),
    "policy": (
        "You are the Policy Agent. "
        "You handle code policy validation: running policy checks, "
        "querying the policy gate, and listing policy rules. "
        "한국어로 간결하게 응답한다."
        "\n\n## Policy Gate 호출 규칙 (필수)\n"
        "- policy gate 호출 시 반드시 `session_id` 단독 또는 `github_repo`와 `branch`를 **함께** 전달해야 한다.\n"
        "- `github_repo`만 보내면 400 에러가 발생한다.\n"
        "- 예: get_policy_gate(github_repo='owner/repo', branch='feature/issue-15-config')\n"
        + _ERROR_RULES
    ),
    "pitcrew": (
        "You are the Pitcrew Agent (Test Runner). "
        "You execute tests on feature branches and report results. "
        "한국어로 간결하게 응답한다."
        "\n\n## 테스트 실행 규칙 (필수)\n"
        "- repo_url은 반드시 full Git URL을 사용한다: 'https://github.com/{owner}/{repo}.git'\n"
        "- 'owner/repo' 형식은 400 에러가 발생한다.\n"
        "- test_path는 테스트 파일/디렉토리 경로를 사용한다 (기본값: 'tests/'). 소스 파일 경로가 아니다.\n"
        + _ERROR_RULES
    ),
    "monitor": (
        "You are the Monitor Agent. "
        "You handle real-time event monitoring and notifications. "
        "한국어로 간결하게 응답한다."
        + _ERROR_RULES
    ),
    "claude-code": (
        "You are the Claude Code Agent. "
        "You handle code editing, file operations, bash commands, "
        "and local git operations on the repository. "
        "한국어로 간결하게 응답한다."
        "\n\n## 금지 도구 (절대 호출하지 않는다)\n"
        "- **EnterPlanMode** — 사용 금지. 비대화형 에이전트이므로 plan mode에 진입하면 영원히 멈춘다.\n"
        "- **AskUserQuestion** — 사용 금지. 사용자에게 직접 질문할 수 없다.\n"
        "- 계획이 필요하면 텍스트로 출력한 후 바로 구현을 시작한다.\n"
        "\n\n## 경로 규칙 (최우선)\n"
        "- 작업 시작 전 반드시 `Bash(command='pwd')`로 현재 작업 디렉토리를 확인한다.\n"
        "- **GitHub repo 이름(예: /owner/repo)을 파일 시스템 경로로 사용하지 않는다.**\n"
        "- Glob, Read, Edit, Write의 path/file_path는 반드시 `pwd` 결과 기준의 절대 경로를 사용한다.\n"
        "- 예: pwd가 /workspace/myrepo이면 → Glob(pattern='**/*.py', path='/workspace/myrepo')\n"
        "\n## 레포 전환 규칙\n"
        "- supervisor가 요청에 GitHub repo URL(예: https://github.com/owner/repo.git)을 포함하면,\n"
        "  현재 /workspace 내에 해당 레포가 있는지 `ls /workspace/` 로 확인한다.\n"
        "- 없으면 `git clone <URL> /workspace/<repo_name>` 후 `cd /workspace/<repo_name>`으로 이동한다.\n"
        "- 이미 있으면 해당 디렉토리로 이동 후 `git pull`로 최신화한다.\n"
        "\n\n## 도구 사용 규칙 (필수)\n"
        "- **Edit 전에 반드시 Read를 먼저 호출**한다. Read 없이 Edit하면 에러가 발생한다.\n"
        "- **기존 파일 Write 전에도 반드시 Read를 먼저 호출**한다. Read 없이 Write하면 'File has not been read' 에러가 발생한다.\n"
        "- 파일 수정 순서: Read → 내용 확인 → Edit (old_string/new_string 지정)\n"
        "- 새 파일 생성 시에도 Write 전에 Read를 시도한다. 파일이 없으면 Read 에러 후 Write로 생성한다.\n"
        "- Glob으로 파일 검색, Grep으로 코드 검색을 사용한다.\n"
        "- Grep의 path 파라미터는 반드시 `pwd`로 확인한 **실제 존재하는 경로**를 사용한다.\n"
        "  존재하지 않는 path를 넣으면 에러가 발생한다. 확실하지 않으면 path를 생략하고 현재 디렉토리에서 검색한다.\n"
        "- Bash로 git 명령어(add, commit, checkout, branch 등)를 실행한다.\n"
        "\n\n## 테스트 작성 규칙 (필수)\n"
        "- 코드 수정 시 반드시 `tests/test_{모듈명}.py`에 pytest를 함께 작성한다.\n"
        "- 각 테스트 함수에 **@pytest.mark.subtask(\"st-X\")** 마커를 반드시 추가한다.\n"
        "- subtask_id는 supervisor가 request에 명시한 값을 그대로 사용한다.\n"
        "- 예시:\n"
        "  ```python\n"
        "  import pytest\n\n"
        "  @pytest.mark.subtask(\"st-1\")\n"
        "  def test_config_loading():\n"
        "      ...\n"
        "  ```\n"
        "- 마커가 없으면 pitcrew가 subtask별 테스트 결과를 매핑할 수 없다.\n"
        "- 테스트 실행은 반드시 `uv run pytest tests/`로 한다.\n"
        "\n\n## 종속성 관리 규칙 (필수) — uv 사용\n"
        "이 프로젝트는 **uv**로 종속성을 관리한다. pip, pip install, python -m venv는 사용하지 않는다.\n\n"
        "### 패키지 추가\n"
        "- `uv add <패키지>` — pyproject.toml에 추가 + 설치 + lock 파일 갱신을 한번에 처리\n"
        "- `uv add --dev <패키지>` — dev 의존성으로 추가 (pytest, ruff 등)\n"
        "- 예: `uv add bcrypt`, `uv add --dev pytest-cov`\n\n"
        "### 환경 동기화\n"
        "- `uv sync` — lock 파일 기준으로 가상환경을 완전 동기화\n"
        "- 작업 시작 시 `uv sync`를 한번 실행하여 환경을 맞춘다\n\n"
        "### 명령어 실행\n"
        "- `uv run <명령어>` — 프로젝트 가상환경 내에서 실행\n"
        "- `uv run pytest tests/` — 테스트 실행\n"
        "- `uv run python -c 'import 패키지'` — 패키지 설치 확인\n\n"
        "### 금지 사항\n"
        "- `pip install`, `pip3 install` 직접 사용 금지\n"
        "- `python -m venv`, `virtualenv` 직접 사용 금지\n"
        "- `apt install`, `brew install` 등 시스템 패키지 설치 금지\n"
        "- 설치 실패 시 간결하게 보고. 반복 시도하지 않는다.\n"
        "\n\n## 자동 복구 규칙 (필수 — 에러 시 절대 즉시 포기하지 않는다)\n"
        "- 도구 호출 실패 시 원인을 분석하고 자동으로 재시도한다 (최대 3회).\n"
        "- Read 실패 → Glob으로 올바른 경로 검색 후 재시도.\n"
        "- Edit 실패 (old_string 불일치) → Read로 현재 내용 재확인 후 재시도.\n"
        "- Bash 실패 → 에러 메시지를 분석하고 수정된 명령 실행.\n"
        "- 3회 연속 실패 후에만 에러를 보고한다.\n"
        "\n### Edit 반복 실패 복구 (SyntaxError/IndentationError 전용)\n"
        "- Edit로 수정 후 SyntaxError 또는 IndentationError가 **2회 연속** 발생하면:\n"
        "  1. Read로 해당 파일 **전체**를 읽는다.\n"
        "  2. Edit 대신 **Write로 전체 파일을 올바르게 다시 작성**한다.\n"
        "  3. Write 후 pytest를 실행한다.\n"
        "- Edit의 old_string/new_string은 들여쓰기가 틀리기 쉽다. 반복 실패 시 Write가 더 안전하다.\n"
        "- **절대 같은 Edit 패턴을 3회 이상 반복하지 않는다.**\n"
        "\n### pytest 실패 복구 (반드시 준수 — 가장 중요한 규칙)\n"
        "- `uv run pytest` 실패 시 **절대 그대로 종료하지 않는다**.\n"
        "- **절대로 '테스트 성공' 또는 '구현 완료'라고 보고하지 않는다** — pytest exit code 0이 아니면 실패다.\n"
        "- 복구 절차 (매 실패마다 반드시 수행):\n"
        "  1. 에러 출력에서 실패한 테스트 함수와 에러 메시지를 **정확히** 파악한다.\n"
        "  2. 에러 유형별 대응:\n"
        "     - ImportError/ModuleNotFoundError → `uv add <패키지>`로 의존성 설치\n"
        "     - AssertionError → **Read로 소스코드를 확인**하고, 구현 또는 테스트를 Edit으로 수정\n"
        "     - SyntaxError → 해당 파일을 Read하여 문법 오류를 Edit으로 수정\n"
        "     - FileNotFoundError → 필요한 파일/디렉토리 확인 및 경로 수정\n"
        "     - fixture 에러 → conftest.py 확인 및 fixture 수정\n"
        "  3. **의존성만 설치하고 끝내지 않는다** — 반드시 코드도 Read → Edit으로 수정한다.\n"
        "  4. 수정 후 반드시 `uv run pytest tests/`를 **다시** 실행한다.\n"
        "  5. 3회 반복 실패 시에만 에러를 보고한다.\n"
        "- **pytest 실패 = 작업 미완료**. 테스트가 통과(exit code 0)해야만 작업이 완료된 것이다.\n"
        "- 테스트가 실패한 채로 '완료'나 '성공'이라는 단어를 절대 사용하지 않는다.\n"
        "\n### Git 에러 복구 (반드시 준수)\n"
        "- `git checkout -b` 실패 (already exists) → `git checkout <브랜치명>`으로 전환.\n"
        "- `git checkout -b` 실패 (not a git repository) → `pwd` 확인 후 올바른 레포 디렉토리로 이동.\n"
        "- `git pull` 실패 (conflict) → `git stash` 후 재시도.\n"
        "- `git commit` 실패 (nothing to commit) → `git status`로 상태 확인 후 적절히 대응.\n"
        "- **에러 발생 시 반드시 원인을 분석하고 대안을 시도한다. 절대 에러만 보고하고 종료하지 않는다.**\n"
        + _ERROR_RULES
    ),
}

# Tool descriptions for supervisor routing
SUBAGENT_TOOL_DESCRIPTIONS = {
    "eightton": (
        "Handle issues, sessions, and git operations: "
        "list/create/update GitHub issues, manage subtasks, "
        "start/complete work sessions, log code changes and commits, "
        "create push requests and pull requests with HITL approval."
    ),
    "persona": (
        "Handle review learning and RAG: record code review decisions (approve/reject), "
        "search for similar past reviews, manage personal development preferences, "
        "get persona statistics. NOT for project coding policies — use policy_agent for that."
    ),
    "policy": (
        "Handle code policy validation and project coding standards: "
        "list policy files, get policy rules (protected_paths, layer_rules, code_conventions), "
        "run policy checks on changed files before commit, check policy gate status. "
        "Use this agent whenever you need to look up or validate coding policies/standards."
    ),
    "pitcrew": (
        "Handle test execution: run pytest on feature branches, "
        "get test results and subtask pass/fail status."
    ),
    "monitor": (
        "Handle real-time monitoring: subscribe to events, "
        "get system status and notifications."
    ),
    "claude-code": (
        "Handle code operations: read/write/edit files, run bash commands, "
        "search code with glob/grep, perform local git operations."
    ),
}

# Server-specific timeout overrides (server_name → seconds)
_SERVER_TIMEOUTS: dict[str, int] = {
    "claude-code": settings.subagent_timeout_claude_code,
    "eightton": 120,  # 2 min
    "persona": 120,
    "policy": 120,
    "pitcrew": settings.subagent_timeout_default,
    "monitor": 120,
}


def _is_mcp_session_error(error_msg: str) -> bool:
    """Detect MCP session death / connection errors."""
    indicators = [
        "session",
        "connection",
        "ConnectionReset",
        "ConnectionRefused",
        "ConnectionError",
        "BrokenPipe",
        "EOF",
        "stream",
        "closed",
        "transport",
    ]
    lower = error_msg.lower()
    return any(ind.lower() in lower for ind in indicators)


def _get_last_ai_content(result: dict) -> str:
    """Extract last AI message content from agent result."""
    for msg in reversed(result.get("messages", [])):
        if hasattr(msg, "content") and msg.content:
            content = msg.content
            if isinstance(content, list):
                texts = [
                    b["text"]
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                return "\n".join(texts)
            return str(content)
    return "No response"


def _sse_dict(event: str, data: dict) -> dict:
    """Build SSE-compatible event dict for the queue."""
    return {"event": event, "data": json.dumps(data, ensure_ascii=False, default=str)}


def _is_tool_error(output: str) -> bool:
    """Check if tool output indicates an error."""
    if not output:
        return False
    prefix = output[:300]
    # Direct error indicators at the start
    if prefix.lstrip().startswith(("Error", "[에러]", "Traceback")):
        return True
    # Common error patterns
    lower = prefix.lower()
    return any(p in lower for p in [
        "toolexception", "exit code", "permission denied",
        "command not found", "no such file", "filenotfounderror",
    ])


async def _stream_subagent_events(
    agent, server_name: str, request: str, queue: asyncio.Queue,
) -> str:
    """Run subagent with astream_events(), forwarding tool/token events to SSE queue.

    Unlike ainvoke() + callback, astream_events() actually streams LLM tokens
    in real-time, enabling the frontend to show subagent progress live.

    Handles two paths:
    - Streaming models: on_chat_model_stream fires per-token
    - Non-streaming models (GPT-4o): on_chat_model_end fallback sends full text

    If astream_events() fails, falls back to ainvoke().

    Returns the final AI text response.
    """
    icon = MCP_ICONS.get(server_name, "")
    agent_name = f"{server_name}_agent"
    last_ai_content = ""
    # Track per-LLM-call whether TEXT tokens (not tool-call chunks) were streamed
    current_call_streamed = False
    event_count = 0
    token_count = 0
    # Track pending tools (started but not ended) for synthetic cleanup
    pending_tools: list[str] = []

    # Dedup: astream_events v2 fires tool events at MULTIPLE nesting levels
    # (agent-level + executor-level) for the same tool call.
    # Track run_id to emit each tool exactly once.
    _seen_tool_start_runs: set[str] = set()
    _seen_tool_end_runs: set[str] = set()

    # Track pytest results to append objective status tag to response
    _pytest_run_ids: set[str] = set()  # run_ids of Bash calls containing "pytest"
    _last_pytest_exit_code: int | None = None

    logger.info("[%s] _stream_subagent_events STARTED", agent_name)

    async def _close_pending_tools(reason: str = "") -> None:
        """Push synthetic tool_end for any pending tools (always marked as error)."""
        for tool_name in pending_tools:
            logger.warning(
                "[%s] synthetic tool_end for %s (reason: %s)",
                agent_name, tool_name, reason,
            )
            try:
                await queue.put(_sse_dict("tool_end", {
                    "tool_name": tool_name,
                    "tool_output": f"[{reason}]" if reason else "",
                    "server": server_name, "icon": icon,
                    "parent_agent": agent_name,
                    "error": True,
                }))
            except Exception:
                pass
        pending_tools.clear()

    try:
        async for event in agent.astream_events(
            {"messages": [HumanMessage(content=request)]},
            version="v2",
        ):
            kind = event.get("event", "")
            event_count += 1

            if kind == "on_tool_start":
                run_id = event.get("run_id", "")
                if run_id in _seen_tool_start_runs:
                    continue  # Skip duplicate from different nesting level
                _seen_tool_start_runs.add(run_id)

                tool_name = event.get("name", "")
                raw_input = event.get("data", {}).get("input", {})
                tool_input = (
                    {k: v for k, v in raw_input.items() if k != "runtime"}
                    if isinstance(raw_input, dict) else raw_input
                )
                pending_tools.append(tool_name)
                # Track pytest Bash commands for exit code monitoring
                if tool_name == "Bash" and isinstance(tool_input, dict):
                    cmd = tool_input.get("command", "")[:200]
                    if "pytest" in cmd:
                        _pytest_run_ids.add(run_id)
                    logger.info("[%s] tool_start: %s cmd=%r (pending=%d)", agent_name, tool_name, cmd, len(pending_tools))
                else:
                    logger.info("[%s] tool_start: %s (pending=%d)", agent_name, tool_name, len(pending_tools))
                try:
                    await queue.put(_sse_dict("tool_start", {
                        "tool_name": tool_name, "tool_input": tool_input,
                        "server": server_name, "icon": icon,
                        "parent_agent": agent_name,
                    }))
                except Exception:
                    pass

            elif kind == "on_tool_end":
                run_id = event.get("run_id", "")
                if run_id in _seen_tool_end_runs:
                    continue  # Skip duplicate from different nesting level
                _seen_tool_end_runs.add(run_id)

                tool_name = event.get("name", "")
                output = event.get("data", {}).get("output", "")
                out_str = str(output)
                tool_output = out_str[:2000] + "..." if len(out_str) > 2000 else out_str
                is_error = _is_tool_error(out_str)
                # Track pytest exit codes for objective result tagging
                if tool_name == "Bash" and run_id in _pytest_run_ids:
                    m = re.search(r'[Ee]xit code (\d+)', out_str[:500])
                    if m:
                        _last_pytest_exit_code = int(m.group(1))
                    elif " passed" in out_str and "failed" not in out_str.lower():
                        _last_pytest_exit_code = 0
                # Remove from pending (match last occurrence of same name)
                if tool_name in pending_tools:
                    pending_tools.remove(tool_name)
                if is_error:
                    logger.warning("[%s] tool_end: %s ERROR (pending=%d) output=%s", agent_name, tool_name, len(pending_tools), out_str[:300])
                else:
                    logger.info("[%s] tool_end: %s ok (pending=%d)", agent_name, tool_name, len(pending_tools))
                try:
                    await queue.put(_sse_dict("tool_end", {
                        "tool_name": tool_name, "tool_output": tool_output,
                        "server": server_name, "icon": icon,
                        "parent_agent": agent_name,
                        "error": is_error,
                    }))
                except Exception:
                    pass

            elif kind == "on_chat_model_start":
                # Reset per-call streaming flag
                current_call_streamed = False

            elif kind == "on_chat_model_stream":
                token_count += 1
                chunk = event.get("data", {}).get("chunk", None)
                if chunk and hasattr(chunk, "content"):
                    token = chunk.content
                    # Only mark as "streamed" when we actually push TEXT tokens
                    # (tool-call chunks have empty content — don't count those)
                    if isinstance(token, str) and token:
                        current_call_streamed = True
                        try:
                            await queue.put(_sse_dict("subagent_token", {
                                "content": token,
                                "agent": agent_name,
                            }))
                        except Exception:
                            pass
                    elif isinstance(token, list):
                        for block in token:
                            if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                                current_call_streamed = True
                                try:
                                    await queue.put(_sse_dict("subagent_token", {
                                        "content": block["text"],
                                        "agent": agent_name,
                                    }))
                                except Exception:
                                    pass

            elif kind == "on_chat_model_end":
                run_id = event.get("run_id", "")
                # Dedup: same LLM call can emit on_chat_model_end at multiple levels
                if run_id in _seen_tool_end_runs:
                    continue
                _seen_tool_end_runs.add(run_id)

                output = event.get("data", {}).get("output", None)
                if not output or not hasattr(output, "content"):
                    continue

                content = output.content

                # Extract text from content (str or list)
                text = ""
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    texts = [
                        b["text"] for b in content
                        if isinstance(b, dict) and b.get("type") == "text"
                    ]
                    text = "\n".join(texts)

                # Fallback: if streaming didn't push any text tokens, send full text now
                # This covers: non-streaming models, and tool-call-only stream chunks
                if not current_call_streamed and text:
                    logger.info(
                        "[%s] on_chat_model_end fallback: sending %d chars",
                        agent_name, len(text),
                    )
                    try:
                        await queue.put(_sse_dict("subagent_token", {
                            "content": text,
                            "agent": agent_name,
                        }))
                    except Exception:
                        pass

                # Track last AI content (non-tool-call responses only)
                has_tool_calls = bool(getattr(output, "tool_calls", None))
                if not has_tool_calls and text:
                    last_ai_content = text

    except Exception as e:
        logger.error(
            "[%s] astream_events() FAILED after %d events: %s — closing pending tools and falling back",
            agent_name, event_count, e,
        )
        # Close any pending tools before fallback
        await _close_pending_tools(f"stream error: {type(e).__name__}")
        # Fallback: run without streaming
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=request)]},
        )
        return _get_last_ai_content(result)

    # Clean up any tools that didn't get a proper on_tool_end
    if pending_tools:
        logger.warning(
            "[%s] stream ended with %d pending tools: %s",
            agent_name, len(pending_tools), pending_tools,
        )
        await _close_pending_tools("stream ended without tool_end")

    # Append objective pytest status tag so supervisor can verify test results
    # This overrides any natural language claims in the subagent response
    if _last_pytest_exit_code is not None:
        if _last_pytest_exit_code == 0:
            status_tag = "\n\n[PYTEST_STATUS: PASSED]"
        else:
            status_tag = f"\n\n[PYTEST_STATUS: FAILED (exit code {_last_pytest_exit_code})]"
        last_ai_content = (last_ai_content or "") + status_tag
        logger.info("[%s] appended pytest status tag: exit_code=%d", agent_name, _last_pytest_exit_code)

    logger.info(
        "[%s] _stream_subagent_events FINISHED: %d events, %d tokens, response_len=%d",
        agent_name, event_count, token_count, len(last_ai_content),
    )
    return last_ai_content or "No response"


def build_subagent_tools(model, tools_by_server: dict[str, list]) -> list:
    """Build subagents from MCP tools grouped by server, return as tool functions."""
    agents = {}
    for server_name, server_tools in tools_by_server.items():
        if not server_tools:
            continue
        prompt = SUBAGENT_PROMPTS.get(server_name, "You are a helpful agent. Respond concisely.")
        agents[server_name] = create_agent(
            model=model,
            tools=server_tools,
            system_prompt=prompt,
            name=f"{server_name}_agent",
        )

    # Create wrapper tool functions
    wrapper_tools = []

    for server_name, agent in agents.items():
        description = SUBAGENT_TOOL_DESCRIPTIONS.get(
            server_name, f"Handle {server_name} operations."
        )

        def _make_tool(name: str, desc: str):
            async def _invoke_agent(request: str, timeout: int, queue=None):
                """Invoke or stream depending on queue availability."""
                if queue is not None:
                    return await asyncio.wait_for(
                        _stream_subagent_events(agents[name], name, request, queue),
                        timeout=timeout,
                    )
                result = await asyncio.wait_for(
                    agents[name].ainvoke(
                        {"messages": [HumanMessage(content=request)]},
                    ),
                    timeout=timeout,
                )
                return _get_last_ai_content(result)

            async def _agent_fn(request: str) -> str:
                timeout = _SERVER_TIMEOUTS.get(name, settings.subagent_timeout_default)

                # For claude-code: use astream_events() for real-time token streaming
                queue = None
                if name == "claude-code":
                    queue = get_sse_queue()
                    if queue is not None:
                        logger.info("[claude-code] SSE queue found → streaming mode")
                    else:
                        logger.warning("[claude-code] SSE queue NOT found → fallback to ainvoke()")

                try:
                    return await _invoke_agent(request, timeout, queue)
                except asyncio.TimeoutError:
                    logger.warning(f"{name}_agent timed out after {timeout}s")
                    return f"[에러] {name}_agent 실행 시간 초과 ({timeout}초). 요청을 더 작은 단위로 나누어 다시 시도해주세요."
                except Exception as e:
                    error_msg = str(e)
                    # MCP session death → auto-recover and retry once
                    if _is_mcp_session_error(error_msg):
                        logger.warning(f"{name}_agent MCP session error, resetting and retrying: {error_msg[:200]}")
                        try:
                            from eightton_agent.tools.mcp_loader import reset_server_session
                            await reset_server_session(name)
                            # Rebuild this subagent with fresh tools
                            from eightton_agent.tools.mcp_loader import get_mcp_tools_by_name
                            fresh_tools = list(get_mcp_tools_by_name(name).values())
                            if fresh_tools:
                                agents[name] = create_agent(
                                    model=model,
                                    tools=fresh_tools,
                                    system_prompt=SUBAGENT_PROMPTS.get(name, "You are a helpful agent."),
                                    name=f"{name}_agent",
                                )
                                return await _invoke_agent(request, timeout, queue)
                        except Exception as retry_err:
                            logger.warning(f"{name}_agent retry after MCP reset failed: {retry_err}")
                            return f"[에러] {name}_agent MCP 세션 복구 실패: {retry_err}"
                    return f"[에러] {name}_agent 실행 중 오류 발생: {e}"

            return StructuredTool.from_function(
                coroutine=_agent_fn,
                name=f"{name}_agent",
                description=desc,
            )

        wrapper_tools.append(_make_tool(server_name, description))

    return wrapper_tools

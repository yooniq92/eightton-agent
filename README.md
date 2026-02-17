# Eightton Agent

Multi-agent orchestration for AI-assisted development workflow.

## Architecture

Supervisor agent routes to domain-specific subagents:

- **Issues Agent** - GitHub issue management
- **Sessions Agent** - Work session tracking
- **Git Agent** - Git operations with HITL approval
- **Persona Agent** - Review learning & RAG context
- **Reports Agent** - Work reports & meeting prep
- **References Agent** - Development references

## Quick Start

```bash
cp .env.example .env
# Edit .env with your API keys
uv sync
uv run python -m eightton_agent.main
```

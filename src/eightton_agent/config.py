"""Application settings."""

from pydantic_settings import BaseSettings


# Available models for the supervisor LLM
AVAILABLE_MODELS = [
    {
        "id": "openai/gpt-4o",
        "name": "GPT-4o",
        "provider": "openai",
    },
    {
        "id": "openai/gpt-4o-mini",
        "name": "GPT-4o Mini",
        "provider": "openai",
    },
    {
        "id": "openai/gpt-5-codex",
        "name": "GPT-5 Codex",
        "provider": "openai",
    },
    {
        "id": "anthropic/claude-sonnet-4-5-20250929",
        "name": "Claude Sonnet 4.5",
        "provider": "anthropic",
    },
]


class Settings(BaseSettings):
    # App
    app_name: str = "eightton-agent"
    host: str = "0.0.0.0"
    port: int = 8080
    debug: bool = False

    # LLM
    default_model: str = "openai/gpt-4o"
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # MCP Server URLs (axmp-system namespace, Streamable HTTP on :21000/mcp/)
    mcp_eightton_url: str = "http://eightton-svc.axmp-system:21000/mcp/"
    mcp_persona_url: str = "http://eightton-persona-svc.axmp-system:21000/mcp/"
    mcp_policy_url: str = "http://eightton-policy-gateway-svc.axmp-system:21000/mcp/"
    mcp_pitcrew_url: str = "http://eightton-pit-crew-svc.axmp-system:21000/mcp/"
    mcp_monitor_url: str = "http://eightton-monitor-svc.axmp-system:21000/mcp/"

    # Claude Code MCP (aiops-app namespace, Streamable HTTP on :8080/mcp)
    mcp_claude_code_url: str = "http://eightton-claude-code.aiops-app:80/mcp"

    # Agent execution
    recursion_limit: int = 150
    subagent_timeout_default: int = 300  # 5 min
    subagent_timeout_claude_code: int = 600  # 10 min

    # MongoDB (for thread storage)
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "eightton_agent"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()

"""Runtime configuration for the Vera AI Engine."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_DEFAULT_TEAM_NAME = "AdityaSharma_Vera"
_DEFAULT_TEAM_MEMBERS = ("Aditya Sharma",)
_DEFAULT_CONTACT_EMAIL = "aditya.sharma_ug23@nsut.ac.in"
_DEFAULT_VERSION = "1.0.0"
_DEFAULT_SUBMITTED_AT = "2026-04-26T08:00:00Z"
_DEFAULT_APPROACH = (
    "Zero-overfitting 4-context hybrid composer with atomic version-diff "
    "adaptation, 6-archetype grounding, provenance guardrails, and "
    "state-machine multi-turn replay engine"
)


def _default_dotenv_path() -> Path:
    """Resolve repo-root .env relative to src/vera/config.py."""
    return Path(__file__).resolve().parents[2] / ".env"


def _parse_dotenv_value(raw: str) -> str:
    """Parse a .env value, handling optional matching single/double quotes and inline comments."""
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
        quote = val[0]
        inner = val[1:-1]
        if quote == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner
    # Strip unquoted inline comment preceded by whitespace
    hash_idx = val.find(" #")
    if hash_idx != -1:
        val = val[:hash_idx].rstrip()
    return val


def load_dotenv_file(env_path: Path | None = None) -> dict[str, str]:
    """Load key=value pairs from .env into os.environ without overwriting existing keys."""
    path = env_path if env_path is not None else _default_dotenv_path()
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded

    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return loaded

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, raw_val = line.partition("=")
        key = key.strip()
        if not key:
            continue
        val = _parse_dotenv_value(raw_val)
        loaded[key] = val
        if key not in os.environ:
            os.environ[key] = val

    return loaded


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _detect_llm_config() -> tuple[str, str, str]:
    """Detect (provider, api_key, ollama_url) from environment variables."""
    explicit_provider = os.environ.get("VERA_LLM_PROVIDER", "").strip().lower()
    explicit_key = os.environ.get("VERA_LLM_API_KEY", "").strip()
    ollama_url = os.environ.get("OLLAMA_URL", "").strip()

    provider_env_map: list[tuple[str, tuple[str, ...]]] = [
        ("gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
        ("anthropic", ("ANTHROPIC_API_KEY",)),
        ("openai", ("OPENAI_API_KEY",)),
        ("deepseek", ("DEEPSEEK_API_KEY",)),
        ("groq", ("GROQ_API_KEY",)),
        ("openrouter", ("OPENROUTER_API_KEY",)),
    ]

    if explicit_provider:
        if explicit_provider in {"none", "off", "disabled", "deterministic"}:
            return ("", "", "")
        if explicit_provider == "ollama":
            return ("ollama", "", ollama_url or "http://localhost:11434")
        if explicit_key:
            return (explicit_provider, explicit_key, ollama_url)
        for prov, env_names in provider_env_map:
            if prov == explicit_provider:
                for env_name in env_names:
                    val = os.environ.get(env_name, "").strip()
                    if val:
                        return (prov, val, ollama_url)
        return (explicit_provider, "", ollama_url)

    for prov, env_names in provider_env_map:
        for env_name in env_names:
            val = os.environ.get(env_name, "").strip()
            if val:
                return (prov, val, ollama_url)

    if explicit_key:
        return ("openai", explicit_key, ollama_url)

    if ollama_url:
        return ("ollama", "", ollama_url)

    return ("", "", "")


@dataclass(slots=True)
class Settings:
    """Application settings loaded from environment variables (and repo-root .env)."""

    # Metadata
    team_name: str = _DEFAULT_TEAM_NAME
    team_members: list[str] = field(default_factory=lambda: list(_DEFAULT_TEAM_MEMBERS))
    contact_email: str = _DEFAULT_CONTACT_EMAIL
    version: str = _DEFAULT_VERSION
    submitted_at: str = _DEFAULT_SUBMITTED_AT
    approach: str = _DEFAULT_APPROACH

    # LLM configuration
    llm_provider: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    ollama_url: str = ""

    # Operational budgets (strictest target across live harness, simulator, and examples)
    tick_deadline_seconds: float = 11.0
    reply_deadline_seconds: float = 11.0
    llm_call_timeout_seconds: float = 7.5
    llm_max_concurrency: int = 6
    max_context_bytes: int = 512_000
    max_actions_per_tick: int = 20

    # Server
    host: str = "0.0.0.0"
    port: int = 8080


def get_settings(env_path: Path | None = None) -> Settings:
    """Create a Settings object from environment variables, loading repo-root .env defaults first."""
    load_dotenv_file(env_path)
    provider, api_key, ollama_url = _detect_llm_config()

    raw_members = os.environ.get("VERA_TEAM_MEMBERS", "").strip()
    if raw_members:
        members = [m.strip() for m in raw_members.split(",") if m.strip()]
    else:
        members = list(_DEFAULT_TEAM_MEMBERS)

    default_port = _env_int("PORT", _env_int("VERA_PORT", 8080))
    default_host = (
        os.environ.get("VERA_HOST", "").strip()
        or os.environ.get("HOST", "").strip()
        or "0.0.0.0"
    )

    return Settings(
        team_name=os.environ.get("VERA_TEAM_NAME", _DEFAULT_TEAM_NAME).strip()
        or _DEFAULT_TEAM_NAME,
        team_members=members,
        contact_email=os.environ.get("VERA_CONTACT_EMAIL", _DEFAULT_CONTACT_EMAIL).strip()
        or _DEFAULT_CONTACT_EMAIL,
        version=os.environ.get("VERA_VERSION", _DEFAULT_VERSION).strip() or _DEFAULT_VERSION,
        submitted_at=os.environ.get("VERA_SUBMITTED_AT", _DEFAULT_SUBMITTED_AT).strip()
        or _DEFAULT_SUBMITTED_AT,
        approach=os.environ.get("VERA_APPROACH", "").strip() or _DEFAULT_APPROACH,
        llm_provider=provider,
        llm_api_key=api_key,
        llm_model=os.environ.get("VERA_LLM_MODEL", "").strip(),
        ollama_url=ollama_url,
        tick_deadline_seconds=_env_float("VERA_TICK_DEADLINE_S", 11.0),
        reply_deadline_seconds=_env_float("VERA_REPLY_DEADLINE_S", 11.0),
        llm_call_timeout_seconds=_env_float("VERA_LLM_TIMEOUT_S", 7.5),
        llm_max_concurrency=max(1, _env_int("VERA_LLM_CONCURRENCY", 6)),
        max_context_bytes=max(1024, _env_int("VERA_MAX_CONTEXT_BYTES", 512_000)),
        max_actions_per_tick=max(1, min(20, _env_int("VERA_MAX_ACTIONS_PER_TICK", 20))),
        host=default_host,
        port=default_port,
    )

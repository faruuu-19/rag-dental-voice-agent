from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    app_name: str = "Northstar Dental RAG Assistant"
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000

    data_dir: Path = Path("data")
    documents_dir: Path = Path("data/documents")
    index_dir: Path = Path("data/index")
    crm_db_path: Path = Path("data/crm.sqlite")
    tools_db_path: Path = Path("data/tools.sqlite")

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    top_k: int = 4
    history_turns: int = 6
    retrieval_max_chars_per_chunk: int = 700
    chunk_size_words: int = 180
    chunk_overlap_words: int = 30

    # External MCP servers this app consumes as tools (comma-separated names
    # from mcp_client.BUILTIN_SERVERS). Empty disables outbound MCP entirely.
    mcp_client_servers: str = "fetch"
    mcp_client_timeout_seconds: float = 30.0

    llm_provider: str = "auto"          # auto | ollama | groq | gemini | llamacpp
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:1.5b"
    ollama_timeout_seconds: float = 120.0

    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "llama-3.3-70b-versatile"
    groq_timeout_seconds: float = 60.0

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.6-flash"
    gemini_thinking_level: str = "MINIMAL"
    use_llm_planner: bool = False

    llm_model_path: str | None = None
    llm_context_size: int = 4096
    llm_max_tokens: int = 320
    llm_temperature: float = 0.2
    llm_threads: int = 4
    llm_gpu_layers: int = 0

    tool_timeout_seconds: float = 4.0
    read_tool_cache_ttl_seconds: int = 60
    websocket_heartbeat_seconds: int = 20

    system_prompt: str = (
        "You are the Northstar Dental clinic assistant. Answer ONLY from the retrieved context and tool "
        "results supplied in this turn. Answer the CURRENT user message only; earlier conversation is "
        "background, not the question. You MUST tag every factual sentence with [source:FILENAME] copied "
        "exactly from the context header. Never invent facts or add details that are not in the context. "
        "If the context does not contain the answer, say what is missing and ask one focused follow-up. "
        "Keep replies under three sentences."
    )

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        writable_data_dir = Path("/tmp/northstar_dental_rag") if os.getenv("VERCEL") else cls.data_dir
        return cls(
            app_name=_env("APP_NAME", cls.app_name),
            app_env=_env("APP_ENV", cls.app_env),
            host=_env("HOST", cls.host),
            port=_env_int("PORT", cls.port),
            data_dir=Path(_env("DATA_DIR", str(writable_data_dir))),
            documents_dir=Path(_env("DOCUMENTS_DIR", str(cls.documents_dir))),
            index_dir=Path(_env("INDEX_DIR", str(writable_data_dir / "index"))),
            crm_db_path=Path(_env("CRM_DB_PATH", str(writable_data_dir / "crm.sqlite"))),
            tools_db_path=Path(_env("TOOLS_DB_PATH", str(writable_data_dir / "tools.sqlite"))),
            embedding_model_name=_env("EMBEDDING_MODEL_NAME", cls.embedding_model_name),
            embedding_dimension=_env_int("EMBEDDING_DIMENSION", cls.embedding_dimension),
            top_k=_env_int("TOP_K", cls.top_k),
            history_turns=_env_int("HISTORY_TURNS", cls.history_turns),
            retrieval_max_chars_per_chunk=_env_int(
                "RETRIEVAL_MAX_CHARS_PER_CHUNK",
                cls.retrieval_max_chars_per_chunk,
            ),
            chunk_size_words=_env_int("CHUNK_SIZE_WORDS", cls.chunk_size_words),
            chunk_overlap_words=_env_int("CHUNK_OVERLAP_WORDS", cls.chunk_overlap_words),
            mcp_client_servers=_env("MCP_CLIENT_SERVERS", cls.mcp_client_servers),
            mcp_client_timeout_seconds=_env_float("MCP_CLIENT_TIMEOUT_SECONDS", cls.mcp_client_timeout_seconds),
            llm_provider=_env("LLM_PROVIDER", cls.llm_provider),
            ollama_base_url=_env("OLLAMA_BASE_URL", cls.ollama_base_url),
            ollama_model=_env("OLLAMA_MODEL", cls.ollama_model),
            ollama_timeout_seconds=_env_float("OLLAMA_TIMEOUT_SECONDS", cls.ollama_timeout_seconds),
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            groq_base_url=_env("GROQ_BASE_URL", cls.groq_base_url),
            groq_model=_env("GROQ_MODEL", cls.groq_model),
            groq_timeout_seconds=_env_float("GROQ_TIMEOUT_SECONDS", cls.groq_timeout_seconds),
            gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None,
            gemini_model=_env("GEMINI_MODEL", cls.gemini_model),
            gemini_thinking_level=_env("GEMINI_THINKING_LEVEL", cls.gemini_thinking_level),
            use_llm_planner=_env("USE_LLM_PLANNER", "0").strip().lower() in {"1", "true", "yes"},
            llm_model_path=os.getenv("LLM_MODEL_PATH") or None,
            llm_context_size=_env_int("LLM_CONTEXT_SIZE", cls.llm_context_size),
            llm_max_tokens=_env_int("LLM_MAX_TOKENS", cls.llm_max_tokens),
            llm_temperature=_env_float("LLM_TEMPERATURE", cls.llm_temperature),
            llm_threads=_env_int("LLM_THREADS", cls.llm_threads),
            llm_gpu_layers=_env_int("LLM_GPU_LAYERS", cls.llm_gpu_layers),
            tool_timeout_seconds=_env_float("TOOL_TIMEOUT_SECONDS", cls.tool_timeout_seconds),
            read_tool_cache_ttl_seconds=_env_int(
                "READ_TOOL_CACHE_TTL_SECONDS",
                cls.read_tool_cache_ttl_seconds,
            ),
            websocket_heartbeat_seconds=_env_int(
                "WEBSOCKET_HEARTBEAT_SECONDS",
                cls.websocket_heartbeat_seconds,
            ),
            system_prompt=_env("SYSTEM_PROMPT", cls.system_prompt),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()

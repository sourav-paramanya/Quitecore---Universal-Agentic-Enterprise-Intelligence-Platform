"""Application settings read from the environment and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["openai", "anthropic", "google_genai", "openai_compatible", "opencode_go"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Operational database (read-only use)
    sql_database_uri: str | None = None
    sql_query_timeout_sec: int = 15
    max_sql_rows: int = 50000

    # LLM
    llm_provider: LLMProvider | None = None  # optional: follows from the model name (see app/llm/factory.py)
    llm_model: str = ""  # one model for both tiers; FAST_/REASONING_LLM_MODEL override per tier
    llm_api_key: str | None = None  # universal fallback; a provider-specific key below wins
    llm_base_url: str | None = None  # used only for openai_compatible
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None
    opencode_api_key: str | None = None
    opencode_base_url: str | None = None  # overrides the default OpenCode Go endpoint
    fast_llm_model: str = ""
    reasoning_llm_model: str = ""
    llm_temperature: float = 0.0

    # API and app state
    app_state_path: Path = Path("data/app_state.sqlite")
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    log_level: str = "INFO"
    cors_origins: str = ""  # comma-separated origins allowed to call the API from a browser (empty = CORS off)

    # Per-date trace logs (logs/YYYY-MM-DD.log): one file per day with the step-by-step request trace.
    trace_enabled: bool = True
    trace_log_dir: Path = Path("logs")
    trace_text_chars: int = 4000  # max chars kept per text field (0 = full)
    trace_date_timezone: str = "Asia/Dhaka"

    # Token prices per 1M tokens, per model tier (unset = cost not computed)
    fast_price_in_per_1m: float | None = None
    fast_price_out_per_1m: float | None = None
    reasoning_price_in_per_1m: float | None = None
    reasoning_price_out_per_1m: float | None = None
    price_currency: str = "USD"

    # Agent budgets
    agent_max_turns: int = 8
    agent_max_sql: int = 6
    agent_timeout_sec: int = 60
    agent_max_input_tokens: int = 150000  # cumulative over the calls of one question (~9k per call)

    # Investigation mode (Phase 4)
    agent_inv_max_turns: int = 14
    agent_inv_max_sql: int = 12
    agent_inv_timeout_sec: int = 90
    agent_inv_max_input_tokens: int = 400000
    agent_forced_min_sec: int = 10

    # Documents
    docs_source_dir: Path = Path("data/docs")
    chroma_persist_dir: Path = Path("data/chroma")
    vector_collection_name: str = "emrd_docs"
    embedding_model: str = "intfloat/multilingual-e5-large"
    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 200

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

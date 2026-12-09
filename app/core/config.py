"""Application settings read from the environment and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["openai", "anthropic", "google_genai", "openai_compatible"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Operational database (read-only use)
    sql_database_uri: str | None = None
    sql_query_timeout_sec: int = 15
    max_sql_rows: int = 50000

    # LLM
    llm_provider: LLMProvider = "openai_compatible"
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    fast_llm_model: str = ""
    reasoning_llm_model: str = ""
    llm_temperature: float = 0.0

    # API and app state
    app_api_key: str | None = None
    app_state_path: Path = Path("data/app_state.sqlite")

    # Agent budgets
    agent_max_turns: int = 8
    agent_max_sql: int = 6
    agent_timeout_sec: int = 60
    agent_max_input_tokens: int = 40000

    # Investigation mode (Phase 4)
    agent_inv_max_turns: int = 14
    agent_inv_max_sql: int = 12
    agent_inv_timeout_sec: int = 90
    agent_inv_max_input_tokens: int = 120000
    agent_forced_min_sec: int = 10

    # Documents
    docs_source_dir: Path = Path("data/docs")
    chroma_persist_dir: Path = Path("data/chroma")
    vector_collection_name: str = "emrd_docs"
    embedding_model: str = "intfloat/multilingual-e5-large"
    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 200


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""Application settings read from the environment and `.env`."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    sql_database_uri: str | None = None
    sql_query_timeout_sec: int = 15


@lru_cache
def get_settings() -> Settings:
    return Settings()

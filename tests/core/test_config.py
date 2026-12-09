from app.core.config import Settings


def test_settings_defaults_without_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SQL_DATABASE_URI", raising=False)
    monkeypatch.delenv("SQL_QUERY_TIMEOUT_SEC", raising=False)
    s = Settings()
    assert s.sql_database_uri is None and s.sql_query_timeout_sec == 15


def test_new_settings_defaults():
    from pathlib import Path

    s = Settings(_env_file=None)
    assert s.agent_max_turns == 8 and s.agent_max_sql == 6 and s.agent_timeout_sec == 60
    assert s.app_state_path == Path("data/app_state.sqlite")
    assert s.llm_provider == "openai_compatible" and s.chunk_size_chars == 1200


def test_investigation_settings_defaults():
    s = Settings(_env_file=None)
    assert (s.agent_inv_max_turns, s.agent_inv_max_sql, s.agent_inv_timeout_sec, s.agent_inv_max_input_tokens, s.agent_forced_min_sec) == (14, 12, 90, 120000, 10)

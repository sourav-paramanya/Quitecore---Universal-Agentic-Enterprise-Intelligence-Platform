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
    assert s.llm_provider is None and s.llm_model == "" and s.chunk_size_chars == 1200


def test_investigation_settings_defaults():
    s = Settings(_env_file=None)
    assert (s.agent_inv_max_turns, s.agent_inv_max_sql, s.agent_inv_timeout_sec, s.agent_inv_max_input_tokens, s.agent_forced_min_sec) == (14, 12, 90, 400000, 10)


def test_provider_keys_default_to_none(monkeypatch):
    # the defaults, whatever keys the developer's shell happens to export
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENCODE_API_KEY", "OPENCODE_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)
    assert (s.openai_api_key, s.anthropic_api_key, s.gemini_api_key, s.opencode_api_key, s.opencode_base_url) == (
        None, None, None, None, None)


def test_provider_keys_read_from_env(monkeypatch):
    for name, value in {"OPENAI_API_KEY": "o", "ANTHROPIC_API_KEY": "a", "GEMINI_API_KEY": "g",
                        "OPENCODE_API_KEY": "oc", "OPENCODE_BASE_URL": "https://x.invalid/v1"}.items():
        monkeypatch.setenv(name, value)
    s = Settings(_env_file=None)
    assert (s.openai_api_key, s.anthropic_api_key, s.gemini_api_key, s.opencode_api_key, s.opencode_base_url) == (
        "o", "a", "g", "oc", "https://x.invalid/v1")


def test_cors_origin_list_splits_and_strips():
    s = Settings(_env_file=None, cors_origins=" http://a.test , ,http://b.test")
    assert s.cors_origin_list == ["http://a.test", "http://b.test"]
    assert Settings(_env_file=None).cors_origin_list == []


def test_host_port_and_prices_default():
    s = Settings(_env_file=None)
    assert (s.app_host, s.app_port, s.log_level, s.fast_price_in_per_1m, s.price_currency) == (
        "127.0.0.1", 8000, "INFO", None, "USD")


def test_env_example_names_only_real_settings():
    import re
    from pathlib import Path
    text = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8")
    names = set(re.findall(r"^#?\s*([A-Z_]+)=", text, re.M))
    assert {"LLM_MODEL", "LLM_API_KEY", "SQL_DATABASE_URI"} <= names
    assert names - {f.upper() for f in Settings.model_fields} == set()

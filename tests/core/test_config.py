from app.core.config import Settings


def test_settings_defaults_without_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SQL_DATABASE_URI", raising=False)
    monkeypatch.delenv("SQL_QUERY_TIMEOUT_SEC", raising=False)
    s = Settings()
    assert s.sql_database_uri is None and s.sql_query_timeout_sec == 15

import pytest

from app.core.trace import Trace, _redact


def test_redact_patterns():
    assert "sk-abcdef123456" not in _redact("api_key=sk-abcdef123456")
    assert "***" in _redact("api_key=sk-abcdef123456")
    assert "abcdef.xyz" not in _redact("Authorization: Bearer abcdef.xyz")
    assert "***@host" in _redact("postgresql://user:secret@host/db")
    assert "oc_sk_1234567890abcdef" not in _redact("oc_sk_1234567890abcdef")


def test_trace_writes_per_date_file_with_header_and_steps(tmp_path):
    t = Trace(user_id="u1", session_id="s1", exchange_id="e1", log_dir=tmp_path, text_chars=4000, enabled=True)
    t.start("Hello", "en", budget={"turns": 8})
    t.step("prepare", input={"question": "Hello"}, output={"entities": ["org 23"]})
    t.llm(1, tier="fast", provider="openai", model="gpt", messages=[],
          reply=object(), usage={"input_tokens": 10, "output_tokens": 2}, cumulative={"input_tokens": 10, "output_tokens": 2})
    t.end("answered", latency_ms=5, llm_calls=1,
          usage_by_tier={"fast": {"input_tokens": 10, "output_tokens": 2},
                         "reasoning": {"input_tokens": 0, "output_tokens": 0}}, cost="0.0 USD")
    files = list(tmp_path.glob("*.log"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "user_id" in text and "u1" in text and "s1" in text and "e1" in text
    assert "STEP prepare" in text and "agent.turn 1" in text and "REQUEST END" in text
    assert "input=10 output=2" in text


def test_llm_step_shows_cached_input_tokens(tmp_path):
    t = Trace(user_id="u", session_id="s", exchange_id="e", log_dir=tmp_path, enabled=True)
    t.llm(1, tier="fast", provider="openai", model="gpt", messages=[], reply=object(),
          usage={"input_tokens": 100, "output_tokens": 10, "input_token_details": {"cache_read": 60}},
          cumulative={"input_tokens": 100, "output_tokens": 10})
    t.llm(2, tier="fast", provider="openai", model="gpt", messages=[], reply=object(),
          usage={"input_tokens": 100, "output_tokens": 10}, cumulative={"input_tokens": 200, "output_tokens": 20})
    text = list(tmp_path.glob("*.log"))[0].read_text(encoding="utf-8")
    assert "total=110 cached=60" in text and "total=110 cached=0" in text


def test_disabled_trace_writes_nothing(tmp_path):
    t = Trace(user_id="u", session_id="s", exchange_id="e", log_dir=tmp_path, enabled=False)
    t.start("x")
    t.step("prepare", output="y")
    t.end("answered", latency_ms=0, llm_calls=0, usage_by_tier={}, cost="-")
    assert list(tmp_path.glob("*.log")) == []


def test_truncation_is_applied(tmp_path):
    t = Trace(user_id="u", session_id="s", exchange_id="e", log_dir=tmp_path, text_chars=10, enabled=True)
    t.step("x", output={"big": "abcdefghijklmnop"})
    text = list(tmp_path.glob("*.log"))[0].read_text(encoding="utf-8")
    assert "truncated" in text


def test_write_failure_is_silent_and_disables(tmp_path):
    try:
        Trace._disabled = False
        blocker = tmp_path / "logs"
        blocker.write_text("not a directory")
        t = Trace(user_id="u", session_id="s", exchange_id="e", log_dir=blocker, enabled=True)
        t.step("x", output="y")  # must not raise
        assert Trace._disabled is True
    finally:
        Trace._disabled = False

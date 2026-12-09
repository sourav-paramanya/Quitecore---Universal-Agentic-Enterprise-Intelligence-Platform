import pytest

from app.core.config import Settings
from app.llm.factory import make_chat_model


def settings(**kw) -> Settings:
    base = {"llm_api_key": "dummy", "fast_llm_model": "m-fast", "reasoning_llm_model": "m-reason"}
    base.update(kw)
    return Settings(_env_file=None, **base)


@pytest.mark.parametrize(
    "provider,cls",
    [
        ("openai", "ChatOpenAI"),
        ("openai_compatible", "ChatOpenAI"),
        ("anthropic", "ChatAnthropic"),
        ("google_genai", "ChatGoogleGenerativeAI"),
    ],
)
def test_factory_builds_each_provider_without_network(provider, cls):
    s = settings(
        llm_provider=provider,
        llm_base_url="https://example.invalid/v1" if provider == "openai_compatible" else None,
    )
    assert type(make_chat_model(s, "fast")).__name__ == cls


def test_factory_uses_tier_model():
    s = settings(llm_provider="openai")
    assert make_chat_model(s, "fast").model_name == "m-fast"
    assert make_chat_model(s, "reasoning").model_name == "m-reason"


def test_openai_compatible_passes_base_url():
    s = settings(llm_provider="openai_compatible", llm_base_url="https://example.invalid/v1")
    assert make_chat_model(s, "fast").openai_api_base == "https://example.invalid/v1"


def test_factory_rejects_empty_model():
    with pytest.raises(ValueError, match="FAST_LLM_MODEL is not set"):
        make_chat_model(settings(llm_provider="openai", fast_llm_model=""), "fast")


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google_genai"])
def test_factory_sets_timeout_and_retries(provider):
    m = make_chat_model(settings(llm_provider=provider, agent_timeout_sec=60), "fast")
    assert m.max_retries == 1
    timeout = getattr(m, "request_timeout", None) or getattr(m, "default_request_timeout", None) or getattr(m, "timeout", None)
    assert timeout == 60


def test_reasoning_tier_uses_investigation_timeout():
    s = settings(llm_provider="openai", agent_timeout_sec=60, agent_inv_timeout_sec=90)
    assert make_chat_model(s, "fast").request_timeout == 60
    assert make_chat_model(s, "reasoning").request_timeout == 90

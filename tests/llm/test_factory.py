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
        ("opencode_go", "ChatOpenAI"),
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


def test_opencode_go_uses_its_default_base_url():
    s = settings(llm_provider="opencode_go")
    m = make_chat_model(s, "fast")
    assert m.openai_api_base == "https://opencode.ai/inference/go/openai/v1"
    assert m.default_headers["User-Agent"] == "Quitecore/0.1.0"


def test_opencode_go_base_url_can_be_overridden():
    s = settings(llm_provider="opencode_go", opencode_base_url="https://proxy.invalid/v1")
    assert make_chat_model(s, "fast").openai_api_base == "https://proxy.invalid/v1"


def test_factory_rejects_empty_model():
    with pytest.raises(ValueError, match="FAST_LLM_MODEL is not set"):
        make_chat_model(settings(llm_provider="openai", fast_llm_model=""), "fast")


@pytest.mark.parametrize("provider", ["openai", "openai_compatible", "opencode_go", "anthropic", "google_genai"])
def test_factory_sets_timeout_and_retries(provider):
    m = make_chat_model(settings(llm_provider=provider, agent_timeout_sec=60), "fast")
    assert m.max_retries == 1
    timeout = getattr(m, "request_timeout", None) or getattr(m, "default_request_timeout", None) or getattr(m, "timeout", None)
    assert timeout == 60


def test_reasoning_tier_uses_investigation_timeout():
    s = settings(llm_provider="openai", agent_timeout_sec=60, agent_inv_timeout_sec=90)
    assert make_chat_model(s, "fast").request_timeout == 60
    assert make_chat_model(s, "reasoning").request_timeout == 90


# ---- provider from the model name: only the model and the key are needed ---------------------------

from app.llm.factory import resolve_provider  # noqa: E402


@pytest.mark.parametrize("model,provider", [
    ("gemini-3.5-flash-lite", "google_genai"), ("models/gemini-2.5-pro", "google_genai"),
    ("claude-haiku-5-5", "anthropic"), ("Claude-Sonnet-5-5", "anthropic"),
    ("gpt-5-mini", "openai"), ("o4-mini", "openai"), ("chatgpt-4o-latest", "openai"),
])
def test_provider_is_inferred_from_the_model_name(model, provider):
    assert resolve_provider(Settings(_env_file=None, llm_model=model)) == provider


def test_unknown_model_with_base_url_is_openai_compatible():
    s = Settings(_env_file=None, llm_model="deepseek-chat", llm_base_url="https://api.deepseek.com")
    assert resolve_provider(s) == "openai_compatible"


def test_unknown_model_without_base_url_says_what_to_set():
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        resolve_provider(Settings(_env_file=None, llm_model="deepseek-chat"))


def test_explicit_provider_wins():
    s = Settings(_env_file=None, llm_model="gemini-3.5-flash-lite", llm_provider="openai_compatible",
                 llm_base_url="https://proxy.invalid/v1")
    assert resolve_provider(s) == "openai_compatible"


def test_llm_model_alone_sets_both_tiers():
    s = Settings(_env_file=None, llm_model="gpt-5-mini", llm_api_key="dummy")
    assert make_chat_model(s, "fast").model_name == "gpt-5-mini"
    assert make_chat_model(s, "reasoning").model_name == "gpt-5-mini"


def test_tier_models_override_llm_model():
    s = Settings(_env_file=None, llm_model="gpt-5-mini", reasoning_llm_model="gpt-5", llm_api_key="dummy")
    assert make_chat_model(s, "fast").model_name == "gpt-5-mini" and make_chat_model(s, "reasoning").model_name == "gpt-5"


def test_base_url_is_never_used_for_a_named_provider():
    """A Gemini/Claude/OpenAI key must go to its own provider, never to a leftover LLM_BASE_URL."""
    s = Settings(_env_file=None, llm_model="gemini-3.5-flash-lite", llm_api_key="dummy",
                 llm_base_url="https://other-host.invalid/v1")
    m = make_chat_model(s, "fast")
    assert type(m).__name__ == "ChatGoogleGenerativeAI" and "other-host" not in str(getattr(m, "base_url", "") or "")
    s = Settings(_env_file=None, llm_model="gpt-5-mini", llm_api_key="dummy", llm_base_url="https://other-host.invalid/v1")
    assert "other-host" not in str(make_chat_model(s, "fast").openai_api_base or "")


# ---- "provider/model" in one setting --------------------------------------------------------------

@pytest.mark.parametrize("value,provider,model", [
    ("gemini/gemini-3.5-flash-lite", "google_genai", "gemini-3.5-flash-lite"),
    ("google/gemini-2.5-pro", "google_genai", "gemini-2.5-pro"),
    ("openai/gpt-5-mini", "openai", "gpt-5-mini"),
    ("anthropic/claude-haiku-5-5", "anthropic", "claude-haiku-5-5"),
    ("claude/claude-haiku-5-5", "anthropic", "claude-haiku-5-5"),
    ("openai_compatible/deepseek-chat", "openai_compatible", "deepseek-chat"),
])
def test_provider_prefix_selects_provider_and_is_stripped(value, provider, model):
    s = Settings(_env_file=None, llm_model=value, llm_api_key="dummy", llm_base_url="https://api.example.invalid/v1")
    assert resolve_provider(s) == provider
    m = make_chat_model(s, "fast")
    name = getattr(m, "model_name", None) or getattr(m, "model", None)
    assert str(name).removeprefix("models/") == model


def test_unknown_prefix_stays_part_of_the_model_name():
    s = Settings(_env_file=None, llm_model="meta-llama/llama-3.3-70b", llm_api_key="dummy",
                 llm_base_url="https://openrouter.invalid/v1")
    assert resolve_provider(s) == "openai_compatible"
    assert make_chat_model(s, "fast").model_name == "meta-llama/llama-3.3-70b"


def test_prefix_wins_over_the_model_name_but_not_over_llm_provider():
    assert resolve_provider(Settings(_env_file=None, llm_model="openai_compatible/gpt-5-mini",
                                     llm_base_url="https://x.invalid/v1")) == "openai_compatible"
    assert resolve_provider(Settings(_env_file=None, llm_model="gemini/gemini-2.5-pro", llm_provider="openai_compatible",
                                     llm_base_url="https://x.invalid/v1")) == "openai_compatible"


def test_tier_models_accept_the_prefix_too():
    s = Settings(_env_file=None, llm_model="gemini/gemini-3.5-flash-lite", reasoning_llm_model="gemini/gemini-2.5-pro",
                 llm_api_key="dummy")
    assert str(make_chat_model(s, "reasoning").model).removeprefix("models/") == "gemini-2.5-pro"


@pytest.mark.parametrize("prefix", ["opencode_go", "opencode-go", "opencode"])
def test_opencode_go_prefix_selects_provider_and_is_stripped(prefix):
    s = Settings(_env_file=None, llm_model=f"{prefix}/deepseek-v4.1-flash", opencode_api_key="dummy")
    assert resolve_provider(s) == "opencode_go"
    m = make_chat_model(s, "fast")
    assert m.model_name == "deepseek-v4.1-flash" and m.openai_api_base == "https://opencode.ai/inference/go/openai/v1"


# ---- provider-specific API keys -------------------------------------------------------------------

def test_provider_specific_key_wins_over_llm_api_key():
    s = settings(llm_provider="openai", openai_api_key="provider-key", llm_api_key="generic-key")
    assert make_chat_model(s, "fast").openai_api_key.get_secret_value() == "provider-key"


def test_llm_api_key_is_the_fallback():
    s = settings(llm_provider="openai", llm_api_key="generic-key")
    assert make_chat_model(s, "fast").openai_api_key.get_secret_value() == "generic-key"


@pytest.mark.parametrize("provider,field,attr", [
    ("anthropic", "anthropic_api_key", "anthropic_api_key"),
    ("google_genai", "gemini_api_key", "google_api_key"),
    ("opencode_go", "opencode_api_key", "openai_api_key"),
])
def test_each_provider_uses_its_own_key(provider, field, attr):
    s = settings(llm_provider=provider, **{field: "provider-key"})
    assert getattr(make_chat_model(s, "fast"), attr).get_secret_value() == "provider-key"

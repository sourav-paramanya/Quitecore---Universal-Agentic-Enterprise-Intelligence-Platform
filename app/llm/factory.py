"""Build a chat model for a tier from settings; the only place that knows provider names.

Only the model name and the API key are required. The provider comes from, in order: LLM_PROVIDER; a provider prefix
on the model ("gemini/gemini-3.5-flash-lite", "openai/...", "anthropic/...", "openai_compatible/...",
"opencode-go/..."); the model name (gemini-* → Google, claude-* → Anthropic, gpt-*/o* → OpenAI); OpenAI-compatible
when LLM_BASE_URL is set. LLM_BASE_URL is used only for openai_compatible; OpenCode Go has its own endpoint, so a
provider's key is never sent to another host.

Keys: a provider-specific key (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENCODE_API_KEY) wins over the
universal LLM_API_KEY. With neither set, the provider SDK's own environment variable is used."""

import logging
import re
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.core.config import LLMProvider, Settings

Tier = Literal["fast", "reasoning"]
log = logging.getLogger("quitecore.llm")

_PROVIDERS = {
    "openai": "openai",
    "openai_compatible": "openai",
    "anthropic": "anthropic",
    "google_genai": "google_genai",
    "opencode_go": "openai",
}
_OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
_PREFIXES: dict[str, LLMProvider] = {
    "gemini": "google_genai", "google": "google_genai", "google_genai": "google_genai",
    "openai": "openai", "anthropic": "anthropic", "claude": "anthropic",
    "openai_compatible": "openai_compatible",
    "opencode_go": "opencode_go", "opencode-go": "opencode_go", "opencode": "opencode_go",
}
_KEY_ATTRS: dict[LLMProvider, str] = {
    "openai": "openai_api_key",
    "anthropic": "anthropic_api_key",
    "google_genai": "gemini_api_key",
    "opencode_go": "opencode_api_key",
    "openai_compatible": "llm_api_key",  # then openai_api_key as a fallback
}
_BY_NAME: list[tuple[re.Pattern, LLMProvider]] = [
    (re.compile(r"^(models/)?(gemini|gemma)"), "google_genai"),
    (re.compile(r"^claude"), "anthropic"),
    (re.compile(r"^(gpt-|chatgpt|o\d)"), "openai"),
]


def split_model(value: str) -> tuple[LLMProvider | None, str]:
    """Map "gemini/gemini-3.5-flash-lite" → ("google_genai", "gemini-3.5-flash-lite"); an unknown prefix (e.g.
    "meta-llama/llama-3", "models/gemini-2.5-pro") stays part of the model name."""
    value = value.strip()
    head, sep, rest = value.partition("/")
    if sep and rest and head.lower() in _PREFIXES:
        return _PREFIXES[head.lower()], rest.strip()
    return None, value


def tier_model(settings: Settings, tier: Tier) -> str:
    """The tier's own model if set, else LLM_MODEL; the reasoning tier falls back to the fast tier."""
    fast = settings.fast_llm_model.strip() or settings.llm_model.strip()
    if tier == "fast":
        return fast
    return settings.reasoning_llm_model.strip() or fast


def resolve_provider(settings: Settings, model: str | None = None) -> LLMProvider:
    prefixed, name = split_model(model if model is not None else tier_model(settings, "fast"))
    if settings.llm_provider:
        return settings.llm_provider
    if prefixed:
        return prefixed
    name = name.lower()
    for pattern, provider in _BY_NAME:
        if pattern.match(name):
            return provider
    if settings.llm_base_url:
        return "openai_compatible"
    raise ValueError(f"Cannot tell the provider of model '{name}': set LLM_PROVIDER "
                     "(openai | anthropic | google_genai | openai_compatible | opencode_go), "
                     "prefix the model with '<provider>/', or set LLM_BASE_URL")


def api_key_for(settings: Settings, provider: LLMProvider) -> str | None:
    """The provider's own key if set, else LLM_API_KEY (then OPENAI_API_KEY for an OpenAI-compatible service)."""
    if provider == "openai_compatible":
        return settings.llm_api_key or settings.openai_api_key
    return getattr(settings, _KEY_ATTRS[provider]) or settings.llm_api_key


def make_chat_model(settings: Settings, tier: Tier) -> BaseChatModel:
    model = tier_model(settings, tier)
    if not model:
        raise ValueError(f"{tier.upper()}_LLM_MODEL is not set (or set LLM_MODEL for both tiers)")
    provider = resolve_provider(settings, model)
    model = split_model(model)[1]
    timeout = settings.agent_timeout_sec if tier == "fast" else settings.agent_inv_timeout_sec
    kwargs: dict = {"temperature": settings.llm_temperature, "timeout": timeout, "max_retries": 1}
    if api_key := api_key_for(settings, provider):
        kwargs["api_key"] = api_key
    if provider == "openai_compatible":
        if settings.llm_base_url:
            kwargs["base_url"] = settings.llm_base_url
    elif provider == "opencode_go":
        kwargs["base_url"] = settings.opencode_base_url or _OPENCODE_GO_BASE_URL
        kwargs["default_headers"] = {"User-Agent": "Quitecore/0.1.0"}
    elif settings.llm_base_url:
        log.warning("LLM_BASE_URL is ignored for provider %s (used only with openai_compatible)", provider)
    return init_chat_model(model, model_provider=_PROVIDERS[provider], **kwargs)

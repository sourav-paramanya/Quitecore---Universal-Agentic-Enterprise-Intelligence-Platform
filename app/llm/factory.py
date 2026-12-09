"""Build a chat model for a tier from settings; the only place that knows provider names.

Only the model name and the API key are required. The provider comes from, in order: LLM_PROVIDER; a provider prefix
on the model ("gemini/gemini-3.5-flash-lite", "openai/...", "anthropic/...", "openai_compatible/..."); the model name
(gemini-* → Google, claude-* → Anthropic, gpt-*/o* → OpenAI); OpenAI-compatible when LLM_BASE_URL is set.
LLM_BASE_URL is used only for openai_compatible, so a provider's key is never sent to another host."""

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
}
_PREFIXES: dict[str, LLMProvider] = {
    "gemini": "google_genai", "google": "google_genai", "google_genai": "google_genai",
    "openai": "openai", "anthropic": "anthropic", "claude": "anthropic",
    "openai_compatible": "openai_compatible",
}
_BY_NAME: list[tuple[re.Pattern, LLMProvider]] = [
    (re.compile(r"^(models/)?(gemini|gemma)"), "google_genai"),
    (re.compile(r"^claude"), "anthropic"),
    (re.compile(r"^(gpt-|chatgpt|o\d)"), "openai"),
]


def split_model(value: str) -> tuple[LLMProvider | None, str]:
    """"gemini/gemini-3.5-flash-lite" → ("google_genai", "gemini-3.5-flash-lite"); an unknown prefix (e.g.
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
                     "(openai | anthropic | google_genai | openai_compatible) or LLM_BASE_URL")


def make_chat_model(settings: Settings, tier: Tier) -> BaseChatModel:
    model = tier_model(settings, tier)
    if not model:
        raise ValueError(f"{tier.upper()}_LLM_MODEL is not set (or set LLM_MODEL for both tiers)")
    provider = resolve_provider(settings, model)
    model = split_model(model)[1]
    timeout = settings.agent_timeout_sec if tier == "fast" else settings.agent_inv_timeout_sec
    kwargs: dict = {"temperature": settings.llm_temperature, "timeout": timeout, "max_retries": 1}
    if settings.llm_api_key:
        kwargs["api_key"] = settings.llm_api_key
    if settings.llm_base_url:
        if provider == "openai_compatible":
            kwargs["base_url"] = settings.llm_base_url
        else:
            log.warning("LLM_BASE_URL is ignored for provider %s (used only with openai_compatible)", provider)
    return init_chat_model(model, model_provider=_PROVIDERS[provider], **kwargs)

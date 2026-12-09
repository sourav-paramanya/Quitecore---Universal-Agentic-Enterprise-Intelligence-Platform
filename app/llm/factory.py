"""Build a chat model for a tier from settings; the only place that knows provider names."""

from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.core.config import Settings

Tier = Literal["fast", "reasoning"]

_PROVIDERS = {
    "openai": "openai",
    "openai_compatible": "openai",
    "anthropic": "anthropic",
    "google_genai": "google_genai",
}


def make_chat_model(settings: Settings, tier: Tier) -> BaseChatModel:
    model = settings.fast_llm_model if tier == "fast" else settings.reasoning_llm_model
    if not model.strip():
        raise ValueError(f"{tier.upper()}_LLM_MODEL is not set")
    timeout = settings.agent_timeout_sec if tier == "fast" else settings.agent_inv_timeout_sec
    kwargs: dict = {"temperature": settings.llm_temperature, "timeout": timeout, "max_retries": 1}
    if settings.llm_api_key:
        kwargs["api_key"] = settings.llm_api_key
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url
    return init_chat_model(model.strip(), model_provider=_PROVIDERS[settings.llm_provider], **kwargs)

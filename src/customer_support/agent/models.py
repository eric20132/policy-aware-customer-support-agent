"""Create the agent's chat model from provider-specific environment settings."""

import os

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_openrouter import ChatOpenRouter


def create_chat_model() -> BaseChatModel:
    """Default to OpenRouter so existing environment files keep working."""
    provider = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()
    providers = {
        "openrouter": (ChatOpenRouter, "nvidia/nemotron-3-ultra-550b-a55b:free"),
        "openai": (ChatOpenAI, "gpt-4.1-mini"),
        "anthropic": (ChatAnthropic, "claude-sonnet-4-5-20250929"),
    }
    if provider not in providers:
        raise ValueError(
            "LLM_PROVIDER must be one of: openrouter, openai, anthropic."
        )

    model_class, default_model = providers[provider]
    key_variable = f"{provider.upper()}_API_KEY"
    api_key = os.getenv(key_variable, "").strip()
    if not api_key:
        raise ValueError(
            f"{key_variable} must be set for LLM_PROVIDER={provider}. "
            "Set it in the project-root .env file or your shell environment."
        )

    model = os.getenv(f"{provider.upper()}_MODEL", "").strip() or default_model
    return model_class(model=model, api_key=api_key, max_retries=2)

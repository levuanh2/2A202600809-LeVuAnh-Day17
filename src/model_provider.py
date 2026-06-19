from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
from langchain_openrouter import ChatOpenRouter


@dataclass
class ProviderConfig:
    """Configuration for a chat model provider.

    Attributes:
        provider: The name of the provider (openai, custom, gemini, anthropic, ollama, openrouter).
        model_name: The name of the model to use.
        temperature: The temperature for generation.
        api_key: Optional API key for authentication.
        base_url: Optional base URL for custom endpoints.
    """

    provider: str
    model_name: str
    temperature: float
    api_key: str | None = None
    base_url: str | None = None


def normalize_provider(value: str) -> str:
    """Normalize provider name by mapping common aliases.

    Args:
        value: The provider name to normalize.

    Returns:
        Normalized lowercase provider name.
    """
    value = value.lower().strip()

    aliases = {
        "anthorpic": "anthropic",
        "anthropic ": "anthropic",
        "openai ": "openai",
        "gemni": "gemini",
        "olang": "ollama",
        "openrouter ": "openrouter",
    }

    for alias, normalized in aliases.items():
        if value.startswith(alias.rstrip()):
            return normalized

    return value


def build_chat_model(config: ProviderConfig):
    """Build a chat model instance for the specified provider.

    Args:
        config: Provider configuration containing provider type and settings.

    Returns:
        An instantiated chat model from LangChain.

    Raises:
        ValueError: If the provider is not supported.
        ImportError: If the required LangChain package is not installed.
    """
    provider = normalize_provider(config.provider)

    if provider == "openai":
        return ChatOpenAI(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key,
        )

    elif provider == "custom":
        if not config.base_url:
            raise ValueError("Custom provider requires base_url")
        return ChatOpenAI(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key or "not-needed",
            base_url=config.base_url,
        )

    elif provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            raise ImportError(
                "langchain-google-genai is required for gemini. "
                "Install with: pip install langchain-google-genai"
            )
        return ChatGoogleGenerativeAI(
            model=config.model_name,
            temperature=config.temperature,
            google_api_key=config.api_key,
        )

    elif provider == "anthropic":
        return ChatAnthropic(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key,
        )

    elif provider == "ollama":
        base_url = config.base_url or "http://localhost:11434"
        return ChatOllama(
            model=config.model_name,
            temperature=config.temperature,
            base_url=base_url,
        )

    elif provider == "openrouter":
        return ChatOpenRouter(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key,
        )

    else:
        raise ValueError(f"Unsupported provider: {provider}")

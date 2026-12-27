"""Environment-backed configuration for the stock research application."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    openai_base_url: str | None
    openai_model: str
    tavily_api_key: str | None
    input_usd_per_1m: float | None
    output_usd_per_1m: float | None
    max_stocks: int = 3


def _optional_rate(name: str) -> float | None:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    try:
        rate = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative number.") from exc
    if rate < 0:
        raise ValueError(f"{name} must be a non-negative number.")
    return rate


def load_settings() -> Settings:
    """Load configuration without requiring credentials for data-only use."""
    workspace_env = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(workspace_env)
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-5.6-luna"),
        tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
        input_usd_per_1m=_optional_rate("OPENAI_INPUT_USD_PER_1M"),
        output_usd_per_1m=_optional_rate("OPENAI_OUTPUT_USD_PER_1M"),
    )


def create_chat_model(settings: Settings) -> ChatOpenAI | None:
    """Create the configured model, or return None when the API key is absent."""
    if not settings.openai_api_key:
        return None
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        reasoning_effort="none",
    )

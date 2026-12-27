"""Typed shared state passed between LangGraph nodes."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ResearchState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    identifiers: list[str]
    intent: str
    securities: list[dict[str, Any]]
    market_data: dict[str, dict[str, Any]]
    technicals: dict[str, dict[str, Any]]
    news: dict[str, list[dict[str, Any]]]
    comparison: dict[str, Any]
    report: str
    sources: list[dict[str, str]]
    warnings: list[str]
    trace: list[dict[str, Any]]
    token_usage: dict[str, Any]
    status: str

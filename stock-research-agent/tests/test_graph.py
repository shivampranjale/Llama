from __future__ import annotations

import json
from datetime import date, timedelta

from langchain_core.messages import AIMessage, HumanMessage

from src.config import Settings
from src.graph import create_research_graph
from src.tools.stock_search import AmbiguousSecurityError


def _market_data(ticker: str) -> dict:
    history = [
        {
            "date": (date(2025, 1, 1) + timedelta(days=index)).isoformat(),
            "open": 100 + index,
            "high": 101 + index,
            "low": 99 + index,
            "close": 100 + index,
            "volume": 1000,
        }
        for index in range(220)
    ]
    return {
        "ticker": ticker,
        "history": history,
        "history_source": {
            "source": "Mock Daily Prices",
            "title": "Mock prices",
            "url": f"https://example.test/{ticker}/history",
            "retrieved_at": "2025-08-08T00:00:00+00:00",
        },
        "fundamentals": {
            "ticker": ticker,
            "company_name": ticker + " Inc.",
            "currency": "USD",
            "quote": {"last_price": 319.0},
            "metrics": {"profit_margin": 0.2, "market_cap": None},
            "source": {
                "source": "Mock Fundamentals",
                "title": "Mock fundamentals",
                "url": f"https://example.test/{ticker}/fundamentals",
                "retrieved_at": "2025-08-08T00:00:00+00:00",
            },
        },
        "retrieved_at": "2025-08-08T00:00:00+00:00",
        "warnings": [],
        "success": True,
    }


def _settings() -> Settings:
    return Settings(None, None, "test-model", None, None, None)


def _resolver(identifier: str) -> dict:
    symbol = identifier.upper()
    return {
        "symbol": symbol,
        "name": f"{symbol} Inc.",
        "exchange": "NASDAQ",
        "currency": "USD",
    }


def _news(ticker: str) -> dict:
    return {
        "ticker": ticker,
        "articles": [
            {
                "title": f"{ticker} source-backed news",
                "publisher": "Example",
                "published_at": "2025-08-08",
                "url": f"https://example.test/{ticker}/news",
                "summary": "Mock article summary.",
                "source": "Mock News",
                "retrieved_at": "2025-08-08T00:00:00+00:00",
            }
        ],
        "warnings": [],
        "success": True,
    }


def test_stock_research_routes_tools_and_generates_cited_report() -> None:
    graph = create_research_graph(
        _settings(),
        security_resolver=_resolver,
        market_fetcher=_market_data,
        news_fetcher=_news,
    )
    result = graph.invoke(
        {
            "query": "Compare the companies.",
            "identifiers": ["AAA", "BBB"],
            "messages": [HumanMessage(content="Compare the companies.")],
        }
    )

    assert result["status"] == "completed"
    assert set(result["market_data"]) == {"AAA", "BBB"}
    assert result["comparison"]["performance"]["series"]["AAA"][0] == 100
    assert "## Sources" in result["report"]
    assert "### Company overview" in result["report"]
    assert "[S1]" in result["report"]
    assert "highest normalized return" in result["report"]
    assert not any("citation IDs without" in warning for warning in result["warnings"])
    assert {trace["node"] for trace in result["trace"]} >= {
        "query_router",
        "ticker_resolver",
        "fetch_market_data",
        "fetch_company_news",
        "technical_analyzer",
        "comparison_analyzer",
        "report_generator",
        "report_validator",
    }


def test_general_request_does_not_call_stock_resolver() -> None:
    def fail_resolver(_: str) -> dict:
        raise AssertionError("general question should not resolve a ticker")

    graph = create_research_graph(_settings(), security_resolver=fail_resolver)
    result = graph.invoke(
        {
            "query": "Explain what a stock exchange is.",
            "identifiers": [],
            "messages": [HumanMessage(content="Explain what a stock exchange is.")],
        }
    )

    assert result["intent"] == "general"
    assert "OPENAI_API_KEY" in result["report"]


def test_ambiguous_security_stops_before_provider_tools() -> None:
    def ambiguous(_: str) -> dict:
        raise AmbiguousSecurityError(
            "Example Corp",
            [
                {"symbol": "EXM", "exchange": "NYSE"},
                {"symbol": "EXM.L", "exchange": "LSE"},
            ],
        )

    def fail_fetcher(_: str) -> dict:
        raise AssertionError("ambiguous security must stop before data collection")

    graph = create_research_graph(
        _settings(),
        security_resolver=ambiguous,
        market_fetcher=fail_fetcher,
        news_fetcher=fail_fetcher,
    )
    result = graph.invoke(
        {
            "query": "Analyze Example Corp",
            "identifiers": ["Example Corp"],
            "messages": [HumanMessage(content="Analyze Example Corp")],
        }
    )

    assert result["status"] == "clarification_required"
    assert "NYSE" in result["report"]


def test_llm_interpretation_uses_source_ids_from_evidence() -> None:
    class CitationModel:
        def invoke(self, messages: list) -> AIMessage:
            evidence = json.loads(messages[-1].content)
            source_id = evidence["sources"][0]["id"]
            return AIMessage(
                content=f"Evidence-backed assessment [{source_id}]",
                response_metadata={
                    "token_usage": {"prompt_tokens": 42, "completion_tokens": 12}
                },
            )

    graph = create_research_graph(
        _settings(),
        llm=CitationModel(),
        security_resolver=_resolver,
        market_fetcher=_market_data,
        news_fetcher=_news,
    )
    result = graph.invoke(
        {
            "query": "Analyze AAA.",
            "identifiers": ["AAA"],
            "messages": [HumanMessage(content="Analyze AAA.")],
        }
    )

    assert "Evidence-backed assessment [S1]" in result["report"]
    assert result["token_usage"]["input_tokens"] == 42
    assert not any("unsupported claims" in item for item in result["warnings"])


def test_empty_llm_interpretation_is_reported_without_failing_research() -> None:
    class EmptyModel:
        def invoke(self, _: list) -> AIMessage:
            return AIMessage(content="")

    graph = create_research_graph(
        _settings(),
        llm=EmptyModel(),
        security_resolver=_resolver,
        market_fetcher=_market_data,
        news_fetcher=_news,
    )
    result = graph.invoke(
        {
            "query": "Analyze AAA.",
            "identifiers": ["AAA"],
            "messages": [HumanMessage(content="Analyze AAA.")],
        }
    )

    assert result["status"] == "completed"
    assert "AI interpretation could not be generated" in result["report"]
    assert any("returned empty text" in item for item in result["warnings"])


def test_router_rejects_more_than_three_symbols() -> None:
    graph = create_research_graph(_settings())
    result = graph.invoke(
        {
            "query": "Compare these.",
            "identifiers": ["A", "B", "C", "D"],
            "messages": [HumanMessage(content="Compare these.")],
        }
    )

    assert result["status"] == "invalid"
    assert any("no more than three" in item for item in result["warnings"])

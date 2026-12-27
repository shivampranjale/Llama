from __future__ import annotations

from typing import ClassVar

import pytest
from yfinance.exceptions import YFException

from src.config import Settings
from src.tools import fundamentals, market_overview, news_search, stock_search
from src.tools.stock_search import AmbiguousSecurityError


def test_us_market_overview_preserves_predefined_screener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, dict[str, object]]] = []

    def fake_screen(query: object, **kwargs: object) -> dict[str, object]:
        calls.append((query, kwargs))
        return {"quotes": [{"symbol": "AAPL", "currency": "USD"}]}

    monkeypatch.setattr(market_overview.yf, "screen", fake_screen)

    result = market_overview.fetch_market_overview("us")

    assert calls == [("most_actives", {"count": 10})]
    assert result["data"].iloc[0]["symbol"] == "AAPL"


def test_nse_market_overview_filters_india_and_nse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, dict[str, object]]] = []

    def fake_screen(query: object, **kwargs: object) -> dict[str, object]:
        calls.append((query, kwargs))
        return {"quotes": [{"symbol": "RELIANCE.NS", "currency": "INR"}]}

    monkeypatch.setattr(market_overview.yf, "screen", fake_screen)

    result = market_overview.fetch_market_overview("nse")

    query, options = calls[0]
    assert query.to_dict() == {
        "operator": "AND",
        "operands": [
            {"operator": "EQ", "operands": ["region", "in"]},
            {"operator": "EQ", "operands": ["exchange", "NSI"]},
        ],
    }
    assert options == {"size": 10, "sortField": "dayvolume", "sortAsc": False}
    assert result["data"].iloc[0]["symbol"] == "RELIANCE.NS"


def test_security_search_disambiguates_exact_ticker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SearchResult:
        quotes: ClassVar[list[dict[str, str]]] = [
            {
                "symbol": "ABC",
                "shortname": "ABC Holdings",
                "exchange": "NYSE",
                "quoteType": "EQUITY",
            },
            {
                "symbol": "ABC.A",
                "shortname": "ABC Class A",
                "exchange": "NASDAQ",
                "quoteType": "EQUITY",
            },
        ]

    monkeypatch.setattr(
        stock_search.yf, "Search", lambda *args, **kwargs: SearchResult()
    )

    assert stock_search.resolve_security("ABC")["symbol"] == "ABC"


def test_security_search_raises_with_exchange_options_for_ambiguous_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SearchResult:
        quotes: ClassVar[list[dict[str, str]]] = [
            {
                "symbol": "XYZ",
                "longname": "XYZ Corporation",
                "exchange": "NYSE",
                "quoteType": "EQUITY",
            },
            {
                "symbol": "XYZ.L",
                "longname": "XYZ Corporation",
                "exchange": "LSE",
                "quoteType": "EQUITY",
            },
        ]

    monkeypatch.setattr(
        stock_search.yf, "Search", lambda *args, **kwargs: SearchResult()
    )

    with pytest.raises(AmbiguousSecurityError, match="NYSE"):
        stock_search.resolve_security("XYZ Corporation")


def test_missing_fundamentals_are_none_and_flagged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTicker:
        info: ClassVar[dict[str, object]] = {}
        fast_info: ClassVar[dict[str, object]] = {}

    monkeypatch.setattr(fundamentals.yf, "Ticker", lambda _: FakeTicker())
    result = fundamentals.get_fundamentals("MISSING")

    assert result["metrics"]["trailing_pe"] is None
    assert result["currency"] == "N/A"
    assert result["source"]["url"].endswith("/MISSING/")
    assert result["warnings"]


def test_news_provider_failure_is_reported_without_tavily_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTicker:
        @property
        def news(self) -> list[dict[str, object]]:
            raise YFException("provider unavailable")

    monkeypatch.setattr(news_search.yf, "Ticker", lambda _: FakeTicker())
    settings = Settings(None, None, "test-model", None, None, None)
    result = news_search.fetch_company_news("TEST", settings)

    assert result["articles"] == []
    assert any("provider unavailable" in warning for warning in result["warnings"])
    assert any("TAVILY_API_KEY" in warning for warning in result["warnings"])


def test_news_uses_tavily_fallback_and_keeps_source_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTicker:
        @property
        def news(self) -> list[dict[str, object]]:
            raise YFException("Yahoo unavailable")

    class FakeSearch:
        def __init__(self, tavily_api_key: str) -> None:
            assert tavily_api_key == "test-key"

        def raw_results(self, **kwargs: object) -> dict[str, object]:
            return {
                "results": [
                    {
                        "title": "Test headline",
                        "source": "Example",
                        "published_date": "2025-08-08",
                        "url": "https://example.test/article",
                        "content": "Short sourced summary.",
                    }
                ]
            }

    monkeypatch.setattr(news_search.yf, "Ticker", lambda _: FakeTicker())
    monkeypatch.setattr(news_search, "TavilySearchAPIWrapper", FakeSearch)
    settings = Settings(None, None, "test-model", "test-key", None, None)

    result = news_search.fetch_company_news("TEST", settings)

    assert result["success"] is True
    assert result["articles"][0]["url"] == "https://example.test/article"
    assert result["articles"][0]["source"] == "Tavily"

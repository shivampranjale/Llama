"""News retrieval from Yahoo Finance and Tavily with explicit provider warnings."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import yfinance as yf
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper

from src.config import Settings, load_settings
from src.utils.citations import utc_now_iso
from src.utils.errors import PROVIDER_ERRORS


def fetch_company_news(
    ticker_symbol: str,
    settings: Settings | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Combine available Yahoo and Tavily articles and retain their source URLs."""
    if not 1 <= limit <= 20:
        raise ValueError("limit must be between 1 and 20.")
    settings = settings or load_settings()
    articles: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_urls: set[str] = set()
    retrieved_at = utc_now_iso()

    try:
        raw_news = yf.Ticker(ticker_symbol).news or []
        for item in raw_news:
            content = item.get("content", item)
            provider_time = content.get("pubDate")
            if not provider_time and content.get("providerPublishTime"):
                provider_time = datetime.fromtimestamp(
                    content["providerPublishTime"], tz=timezone.utc
                ).isoformat()
            canonical = content.get("canonicalUrl") or {}
            url = canonical.get("url") if isinstance(canonical, dict) else canonical
            if not url:
                url = item.get("link", "")
            title = content.get("title") or item.get("title") or ""
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            articles.append(
                {
                    "title": title,
                    "publisher": _publisher(content, item),
                    "published_at": provider_time or "N/A",
                    "url": url,
                    "summary": _summary(content, item),
                    "source": "Yahoo Finance",
                    "retrieved_at": retrieved_at,
                }
            )
    except PROVIDER_ERRORS as exc:
        warnings.append(f"Yahoo Finance news unavailable for {ticker_symbol}: {exc}")

    if len(articles) < limit:
        if not settings.tavily_api_key:
            warnings.append(
                "Tavily news fallback was not used because TAVILY_API_KEY is not configured."
            )
        else:
            try:
                searcher = TavilySearchAPIWrapper(
                    tavily_api_key=settings.tavily_api_key
                )
                result = searcher.raw_results(
                    query=f"{ticker_symbol} stock company news",
                    max_results=limit - len(articles),
                    search_depth="advanced",
                    include_answer=False,
                    include_raw_content=False,
                )
                for item in result.get("results", []):
                    url = item.get("url", "")
                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)
                    articles.append(
                        {
                            "title": item.get("title") or "",
                            "publisher": item.get("source") or "",
                            "published_at": item.get("published_date") or "N/A",
                            "url": url,
                            "summary": (item.get("content") or "")[:500],
                            "source": "Tavily",
                            "retrieved_at": retrieved_at,
                        }
                    )
            except PROVIDER_ERRORS as exc:
                warnings.append(f"Tavily news search failed for {ticker_symbol}: {exc}")

    return {
        "ticker": ticker_symbol.upper(),
        "articles": articles[:limit],
        "retrieved_at": retrieved_at,
        "warnings": warnings,
        "success": bool(articles),
    }


def _publisher(content: dict[str, Any], item: dict[str, Any]) -> str:
    provider = content.get("provider") or item.get("publisher") or {}
    if isinstance(provider, dict):
        return provider.get("displayName") or provider.get("name") or "N/A"
    return str(provider) if provider else "N/A"


def _summary(content: dict[str, Any], item: dict[str, Any]) -> str:
    summary = content.get("summary") or item.get("summary") or ""
    return str(summary)[:500]

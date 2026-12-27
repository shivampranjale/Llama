"""Yahoo Finance security search and identifier resolution."""

from __future__ import annotations

from typing import Any

import yfinance as yf


class AmbiguousSecurityError(ValueError):
    """Raised when an identifier matches multiple exchange-listed securities."""

    def __init__(self, query: str, candidates: list[dict[str, Any]]) -> None:
        self.query = query
        self.candidates = candidates
        options = ", ".join(
            f"{item['symbol']} ({item.get('exchange') or 'exchange unavailable'})"
            for item in candidates
        )
        super().__init__(f"'{query}' is ambiguous. Choose one of: {options}")


def _security_from_quote(quote: dict[str, Any]) -> dict[str, Any]:
    return {
        "symbol": str(quote.get("symbol", "")).upper(),
        "name": quote.get("longname") or quote.get("shortname") or quote.get("symbol"),
        "exchange": quote.get("exchDisp") or quote.get("exchange") or "N/A",
        "currency": quote.get("currency") or "N/A",
        "quote_type": quote.get("quoteType") or "N/A",
    }


def search_securities(query: str, max_results: int = 10) -> list[dict[str, Any]]:
    """Search for tradeable securities; callers can present all matches for selection."""
    normalized = query.strip()
    if not normalized:
        raise ValueError("Enter a company name or ticker symbol.")
    if not 1 <= max_results <= 25:
        raise ValueError("max_results must be between 1 and 25.")

    search = yf.Search(normalized, max_results=max_results)
    quotes = getattr(search, "quotes", [])
    results = [
        _security_from_quote(quote)
        for quote in quotes
        if quote.get("quoteType") in {"EQUITY", "ETF"} and quote.get("symbol")
    ]
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for security in results:
        if security["symbol"] not in seen:
            seen.add(security["symbol"])
            unique.append(security)
    return unique


def resolve_security(query: str) -> dict[str, Any]:
    """Resolve an exact ticker/name or raise with candidate exchange details."""
    candidates = search_securities(query)
    if not candidates:
        raise LookupError(f"No listed equity or ETF found for '{query}'.")

    normalized = query.strip().casefold()
    exact_symbol = [
        item for item in candidates if item["symbol"].casefold() == normalized
    ]
    if len(exact_symbol) == 1:
        return exact_symbol[0]

    exact_name = [
        item for item in candidates if str(item["name"]).casefold() == normalized
    ]
    if len(exact_name) == 1:
        return exact_name[0]
    if len(exact_name) > 1:
        raise AmbiguousSecurityError(query, exact_name)
    if len(candidates) == 1:
        return candidates[0]
    raise AmbiguousSecurityError(query, candidates)

"""Fundamental and quote retrieval from Yahoo Finance."""

from __future__ import annotations

from typing import Any

import yfinance as yf

from src.utils.citations import as_float, source_record, utc_now_iso
from src.utils.errors import PROVIDER_ERRORS

FUNDAMENTAL_FIELDS = {
    "marketCap": "market_cap",
    "trailingPE": "trailing_pe",
    "forwardPE": "forward_pe",
    "priceToBook": "price_to_book",
    "returnOnEquity": "return_on_equity",
    "revenueGrowth": "revenue_growth",
    "earningsGrowth": "earnings_growth",
    "profitMargins": "profit_margin",
    "debtToEquity": "debt_to_equity",
    "currentRatio": "current_ratio",
}


def get_fundamentals(ticker_symbol: str) -> dict[str, Any]:
    """Return available fundamentals, quote metadata, provenance, and warnings."""
    retrieved_at = utc_now_iso()
    warnings: list[str] = []
    ticker = yf.Ticker(ticker_symbol)
    info: dict[str, Any] = {}
    try:
        info = ticker.info or {}
    except PROVIDER_ERRORS as exc:
        warnings.append(
            f"{ticker_symbol}: Yahoo Finance fundamentals unavailable: {exc}"
        )

    metrics = {
        output_name: as_float(info.get(provider_name))
        for provider_name, output_name in FUNDAMENTAL_FIELDS.items()
    }
    missing = [name for name, value in metrics.items() if value is None]
    if missing:
        warnings.append(
            f"{ticker_symbol}: fundamentals unavailable for {', '.join(missing)}."
        )

    fast_info: Any = {}
    try:
        fast_info = ticker.fast_info
    except PROVIDER_ERRORS as exc:
        warnings.append(f"{ticker_symbol}: Yahoo Finance quote unavailable: {exc}")

    def fast_value(key: str) -> Any:
        try:
            return fast_info.get(key)
        except (AttributeError, KeyError):
            return None

    currency = info.get("currency") or fast_value("currency")
    company_name = (
        info.get("longName") or info.get("shortName") or ticker_symbol.upper()
    )
    return {
        "ticker": ticker_symbol.upper(),
        "company_name": company_name,
        "currency": currency or "N/A",
        "quote": {
            "last_price": as_float(fast_value("lastPrice")),
            "previous_close": as_float(fast_value("previousClose")),
            "day_high": as_float(fast_value("dayHigh")),
            "day_low": as_float(fast_value("dayLow")),
            "market_cap": metrics["market_cap"],
        },
        "metrics": metrics,
        "source": source_record(
            "Yahoo Finance",
            retrieved_at,
            f"https://finance.yahoo.com/quote/{ticker_symbol.upper()}/",
        ),
        "retrieved_at": retrieved_at,
        "warnings": warnings,
    }

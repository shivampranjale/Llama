"""Daily history collection for stock research."""

from __future__ import annotations

from typing import Any

import pandas as pd
import yfinance as yf

from src.tools.fundamentals import get_fundamentals
from src.utils.citations import source_record, utc_now_iso
from src.utils.errors import PROVIDER_ERRORS


def fetch_historical_prices(ticker_symbol: str, period: str = "1y") -> dict[str, Any]:
    """Fetch daily OHLCV history and serialize it for LangGraph state."""
    retrieved_at = utc_now_iso()
    warnings: list[str] = []
    try:
        history = yf.Ticker(ticker_symbol).history(
            period=period,
            interval="1d",
            auto_adjust=True,
        )
    except PROVIDER_ERRORS as exc:
        history = pd.DataFrame()
        warnings.append(f"{ticker_symbol}: historical prices unavailable: {exc}")

    if history.empty:
        warnings.append(f"{ticker_symbol}: no historical price rows were returned.")
        rows: list[dict[str, Any]] = []
    else:
        close_column = "Close" if "Close" in history else None
        if close_column is None:
            warnings.append(f"{ticker_symbol}: history did not include closing prices.")
            rows = []
        else:
            usable = history.dropna(subset=["Close"])
            rows = [
                {
                    "date": pd.Timestamp(index).date().isoformat(),
                    "open": _number(row.get("Open")),
                    "high": _number(row.get("High")),
                    "low": _number(row.get("Low")),
                    "close": _number(row.get("Close")),
                    "volume": _number(row.get("Volume")),
                }
                for index, row in usable.iterrows()
            ]

    return {
        "ticker": ticker_symbol.upper(),
        "history": rows,
        "source": source_record(
            "Yahoo Finance daily prices",
            retrieved_at,
            f"https://finance.yahoo.com/quote/{ticker_symbol.upper()}/history/",
        ),
        "retrieved_at": retrieved_at,
        "warnings": warnings,
    }


def collect_market_data(ticker_symbol: str, period: str = "1y") -> dict[str, Any]:
    """Combine history and fundamentals while preserving each provider warning."""
    history = fetch_historical_prices(ticker_symbol, period)
    fundamentals = get_fundamentals(ticker_symbol)
    warnings = history["warnings"] + fundamentals["warnings"]
    has_fundamentals = any(
        value is not None for value in fundamentals.get("metrics", {}).values()
    ) or any(value is not None for value in fundamentals.get("quote", {}).values())
    return {
        "ticker": ticker_symbol.upper(),
        "history": history["history"],
        "history_source": history["source"],
        "fundamentals": fundamentals,
        "retrieved_at": utc_now_iso(),
        "warnings": warnings,
        "success": bool(history["history"] or has_fundamentals),
    }


def _number(value: Any) -> float | int | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return int(number) if number.is_integer() else number

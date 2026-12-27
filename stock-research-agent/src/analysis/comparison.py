"""Cross-security performance normalization and rule-based comparison."""

from __future__ import annotations

from typing import Any

import pandas as pd


def normalize_performance(
    securities: list[dict[str, Any]],
    market_data: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Normalize each history to 100 on the first date shared by all symbols."""
    price_series: dict[str, pd.Series] = {}
    warnings: list[str] = []
    currencies: dict[str, str] = {}
    for security in securities:
        ticker = security["symbol"]
        data = market_data.get(ticker, {})
        currencies[ticker] = (
            data.get("fundamentals", {}).get("currency")
            or security.get("currency")
            or "N/A"
        )
        rows = data.get("history", [])
        frame = pd.DataFrame(rows)
        if frame.empty or not {"date", "close"}.issubset(frame.columns):
            warnings.append(f"{ticker}: no usable closing prices for comparison.")
            continue
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        frame = frame.dropna(subset=["date", "close"]).drop_duplicates("date")
        series = frame.set_index("date")["close"].sort_index()
        if not series.empty:
            price_series[ticker] = series

    if len(price_series) != len(securities):
        warnings.append(
            "The normalized chart requires valid price history for every selected security."
        )
    if not price_series:
        return {
            "dates": [],
            "series": {},
            "returns_pct": {},
            "currencies": currencies,
            "common_start": None,
            "common_end": None,
            "warnings": warnings,
        }

    aligned = pd.concat(price_series, axis=1, join="inner").dropna()
    if aligned.empty:
        warnings.append("No shared trading dates were available for normalization.")
        return {
            "dates": [],
            "series": {},
            "returns_pct": {},
            "currencies": currencies,
            "common_start": None,
            "common_end": None,
            "warnings": warnings,
        }

    normalized = aligned.divide(aligned.iloc[0]).multiply(100)
    series_result = {
        ticker: [float(value) for value in normalized[ticker].tolist()]
        for ticker in normalized.columns
    }
    returns_pct = {
        ticker: float(normalized[ticker].iloc[-1] - 100)
        for ticker in normalized.columns
    }
    if len(price_series) != len(securities):
        warnings.append(
            "Comparison dates use the shared history of securities with available data."
        )
    return {
        "dates": [date.date().isoformat() for date in normalized.index],
        "series": series_result,
        "returns_pct": returns_pct,
        "currencies": currencies,
        "common_start": normalized.index[0].date().isoformat(),
        "common_end": normalized.index[-1].date().isoformat(),
        "warnings": warnings,
    }


def compare_fundamentals(
    securities: list[dict[str, Any]],
    market_data: dict[str, dict[str, Any]],
    technicals: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize available metrics without creating a score or investment ranking."""
    strengths: dict[str, list[str]] = {}
    weaknesses: dict[str, list[str]] = {}
    rows: dict[str, dict[str, Any]] = {}
    for security in securities:
        ticker = security["symbol"]
        fundamentals = market_data.get(ticker, {}).get("fundamentals", {})
        metrics = fundamentals.get("metrics", {})
        technical = technicals.get(ticker, {})
        tech_metrics = technical.get("metrics", {})
        rows[ticker] = {
            "currency": fundamentals.get("currency")
            or security.get("currency")
            or "N/A",
            **metrics,
            **tech_metrics,
        }
        positive: list[str] = []
        risk: list[str] = []
        return_pct = tech_metrics.get("one_year_return_pct")
        margin = metrics.get("profit_margin")
        earnings_growth = metrics.get("earnings_growth")
        if return_pct is not None and return_pct > 0:
            positive.append(f"Positive one-year price return ({return_pct:.2f}%).")
        elif return_pct is not None and return_pct < 0:
            risk.append(f"Negative one-year price return ({return_pct:.2f}%).")
        if margin is not None and margin > 0:
            positive.append(f"Positive reported profit margin ({margin:.2%}).")
        elif margin is not None and margin < 0:
            risk.append(f"Negative reported profit margin ({margin:.2%}).")
        if earnings_growth is not None and earnings_growth > 0:
            positive.append(
                f"Positive reported earnings growth ({earnings_growth:.2%})."
            )
        elif earnings_growth is not None and earnings_growth < 0:
            risk.append(f"Negative reported earnings growth ({earnings_growth:.2%}).")
        if not positive:
            positive.append(
                "No positive screen could be established from available metrics."
            )
        if not risk:
            risk.append(
                "No negative screen could be established from available metrics."
            )
        strengths[ticker] = positive
        weaknesses[ticker] = risk

    return {
        "metrics": rows,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "disclaimer": (
            "These rule-based observations are not an investment ranking or a buy/sell recommendation."
        ),
    }

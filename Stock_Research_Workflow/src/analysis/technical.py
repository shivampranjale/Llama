"""Deterministic technical indicators calculated from daily closing prices."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def calculate_technicals(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute price indicators; unavailable values stay None with explanations."""
    if not history:
        return {
            "metrics": _empty_metrics(),
            "warnings": ["No historical prices; technical indicators are unavailable."],
        }

    frame = pd.DataFrame(history)
    if not {"date", "close"}.issubset(frame.columns):
        return {
            "metrics": _empty_metrics(),
            "warnings": ["Historical data is missing dates or close prices."],
        }
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = (
        frame.dropna(subset=["date", "close"])
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .set_index("date")
    )
    close = frame["close"].astype(float)
    if close.empty:
        return {
            "metrics": _empty_metrics(),
            "warnings": [
                "No valid closing prices; technical indicators are unavailable."
            ],
        }

    metrics = _empty_metrics()
    metrics["as_of"] = frame.index[-1].date().isoformat()
    metrics["one_year_return_pct"] = _return_pct(close.iloc[0], close.iloc[-1])
    metrics["week_52_high"] = _finite_or_none(close.tail(252).max())
    metrics["week_52_low"] = _finite_or_none(close.tail(252).min())

    for window in (20, 50, 200):
        values = close.rolling(window=window, min_periods=window).mean()
        metrics[f"sma_{window}"] = _finite_or_none(values.iloc[-1])
    metrics["ema_20"] = _finite_or_none(
        close.ewm(span=20, adjust=False, min_periods=20).mean().iloc[-1]
    )

    changes = close.diff()
    average_gain = (
        changes.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    )
    average_loss = (
        -changes.clip(upper=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    )
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + relative_strength))
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_gain == 0) & (average_loss > 0), 0)
    metrics["rsi_14"] = _finite_or_none(rsi.iloc[-1])

    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema_12 - ema_26
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    metrics["macd"] = _finite_or_none(macd.iloc[-1])
    metrics["macd_signal"] = _finite_or_none(signal.iloc[-1])
    metrics["macd_histogram"] = _finite_or_none((macd - signal).iloc[-1])

    daily_returns = close.pct_change().dropna()
    if len(daily_returns) >= 2:
        metrics["historical_volatility_annualized_pct"] = _finite_or_none(
            daily_returns.std(ddof=1) * np.sqrt(252) * 100
        )

    warnings = []
    required = {
        "sma_20": 20,
        "sma_50": 50,
        "sma_200": 200,
        "rsi_14": 15,
        "macd": 26,
        "macd_signal": 34,
        "historical_volatility_annualized_pct": 3,
    }
    for key, count in required.items():
        if len(close) < count or metrics[key] is None:
            warnings.append(
                f"{key.upper()} unavailable: requires sufficient valid history "
                f"(at least {count} trading observations)."
            )
    if metrics["one_year_return_pct"] is not None and len(close) < 200:
        warnings.append(
            "One-year return is based on the available history, which is shorter "
            "than a typical trading year."
        )
    return {"metrics": metrics, "warnings": warnings}


def _empty_metrics() -> dict[str, Any]:
    return {
        "as_of": None,
        "one_year_return_pct": None,
        "sma_20": None,
        "sma_50": None,
        "sma_200": None,
        "ema_20": None,
        "rsi_14": None,
        "macd": None,
        "macd_signal": None,
        "macd_histogram": None,
        "historical_volatility_annualized_pct": None,
        "week_52_high": None,
        "week_52_low": None,
    }


def _return_pct(start: float, end: float) -> float | None:
    if not np.isfinite(start) or not np.isfinite(end) or start == 0:
        return None
    return _finite_or_none((end / start - 1) * 100)


def _finite_or_none(value: Any) -> float | None:
    if value is None or pd.isna(value) or not np.isfinite(value):
        return None
    return float(value)

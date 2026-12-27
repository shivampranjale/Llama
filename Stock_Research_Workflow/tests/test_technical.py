from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.analysis.technical import calculate_technicals


def _history(values: list[float]) -> list[dict[str, object]]:
    start = date(2024, 1, 1)
    return [
        {"date": (start + timedelta(days=index)).isoformat(), "close": value}
        for index, value in enumerate(values)
    ]


def test_indicators_use_closing_prices_deterministically() -> None:
    result = calculate_technicals(_history([float(value) for value in range(1, 221)]))
    metrics = result["metrics"]

    assert metrics["sma_20"] == pytest.approx(210.5)
    assert metrics["sma_50"] == pytest.approx(195.5)
    assert metrics["sma_200"] == pytest.approx(120.5)
    assert metrics["one_year_return_pct"] == pytest.approx((220 / 1 - 1) * 100)
    assert metrics["rsi_14"] == pytest.approx(100)
    assert metrics["historical_volatility_annualized_pct"] is not None
    assert not any(
        "MACD_SIGNAL unavailable" in warning for warning in result["warnings"]
    )


def test_insufficient_history_discloses_unavailable_indicators() -> None:
    result = calculate_technicals(_history([10.0, 11.0, 12.0]))

    assert result["metrics"]["sma_20"] is None
    assert result["metrics"]["macd_signal"] is None
    assert result["metrics"]["week_52_high"] == 12.0
    assert result["warnings"]


def test_invalid_history_returns_missing_values() -> None:
    result = calculate_technicals([{"date": "not-a-date", "close": "N/A"}])

    assert result["metrics"]["one_year_return_pct"] is None
    assert result["warnings"]

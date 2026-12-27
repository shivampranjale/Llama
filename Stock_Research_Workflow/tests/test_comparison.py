from __future__ import annotations

from src.analysis.comparison import compare_fundamentals, normalize_performance


def test_normalization_uses_shared_start_and_currency_labels() -> None:
    securities = [
        {"symbol": "AAA", "currency": "USD"},
        {"symbol": "BBB", "currency": "EUR"},
    ]
    market_data = {
        "AAA": {
            "history": [
                {"date": "2025-01-01", "close": 10},
                {"date": "2025-01-02", "close": 12},
            ]
        },
        "BBB": {
            "history": [
                {"date": "2025-01-01", "close": 20},
                {"date": "2025-01-02", "close": 18},
            ]
        },
    }

    result = normalize_performance(securities, market_data)

    assert result["series"] == {"AAA": [100.0, 120.0], "BBB": [100.0, 90.0]}
    assert result["returns_pct"] == {"AAA": 20.0, "BBB": -10.0}
    assert result["currencies"] == {"AAA": "USD", "BBB": "EUR"}
    assert result["common_start"] == "2025-01-01"


def test_no_shared_dates_returns_warning_instead_of_fabricating_series() -> None:
    result = normalize_performance(
        [{"symbol": "AAA"}, {"symbol": "BBB"}],
        {
            "AAA": {"history": [{"date": "2025-01-01", "close": 1}]},
            "BBB": {"history": [{"date": "2025-01-02", "close": 2}]},
        },
    )

    assert result["series"] == {}
    assert any("shared trading dates" in warning for warning in result["warnings"])


def test_rule_based_comparison_reports_missing_metrics_as_unknown() -> None:
    result = compare_fundamentals(
        [{"symbol": "AAA"}],
        {"AAA": {"fundamentals": {"metrics": {"profit_margin": None}}}},
        {"AAA": {"metrics": {"one_year_return_pct": None}}},
    )

    assert "No positive screen" in result["strengths"]["AAA"][0]
    assert "No negative screen" in result["weaknesses"]["AAA"][0]

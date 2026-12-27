"""Market-overview screens for US and NSE-listed equities."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
import yfinance as yf
from yfinance import EquityQuery

from src.utils.citations import utc_now_iso

Market = Literal["us", "nse"]


def fetch_market_overview(market: Market) -> dict[str, Any]:
    """Fetch the most active equities for the selected market."""
    if market == "us":
        result = yf.screen("most_actives", count=10)
    elif market == "nse":
        query = EquityQuery(
            "and",
            [
                EquityQuery("eq", ["region", "in"]),
                EquityQuery("eq", ["exchange", "NSI"]),
            ],
        )
        result = yf.screen(
            query,
            size=10,
            sortField="dayvolume",
            sortAsc=False,
        )
    else:
        raise ValueError(f"Unsupported market overview: {market}")

    return {
        "data": pd.DataFrame(result.get("quotes", [])),
        "retrieved_at": utc_now_iso(),
    }

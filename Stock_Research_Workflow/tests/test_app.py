from pathlib import Path
from typing import Any

import streamlit as st
import yfinance as yf
from streamlit.testing.v1 import AppTest

import src.graph
import src.tools.stock_search


def test_added_listing_is_submitted_when_running_research(
    monkeypatch: Any,
) -> None:
    calls: list[dict[str, Any]] = []
    screen_calls: list[tuple[object, dict[str, object]]] = []

    class FakeGraph:
        def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
            calls.append(state)
            return {
                "status": "completed",
                "report": "# Research complete",
                "securities": [],
                "warnings": [],
                "token_usage": {},
                "trace": [],
                "sources": [],
            }

    def fake_screen(query: object, **kwargs: object) -> dict[str, object]:
        screen_calls.append((query, kwargs))
        return {"quotes": []}

    monkeypatch.setattr(src.graph, "create_research_graph", lambda _: FakeGraph())
    monkeypatch.setattr(
        src.tools.stock_search,
        "search_securities",
        lambda _: [
            {
                "symbol": "BBIT",
                "name": "Test listing",
                "exchange": "NASDAQ",
                "currency": "USD",
            }
        ],
    )
    monkeypatch.setattr(yf, "screen", fake_screen)
    st.cache_data.clear()

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=30,
    )
    app.session_state["search_candidates"] = [
        {
            "symbol": "BBIT",
            "name": "Test listing",
            "exchange": "NASDAQ",
            "currency": "USD",
        }
    ]
    app.run()
    assert screen_calls[0] == ("most_actives", {"count": 10})
    next(button for button in app.button if button.label == "Add listing").click().run()
    next(
        button for button in app.button if button.label == "Run research"
    ).click().run()

    assert not app.exception, app.exception
    assert len(calls) == 1
    assert calls[0]["identifiers"] == ["BBIT"]

    next(radio for radio in app.radio if radio.label == "Equity market").set_value(
        "NSE Equities"
    ).run()
    nse_query, nse_options = screen_calls[-1]
    assert nse_query.to_dict() == {
        "operator": "AND",
        "operands": [
            {"operator": "EQ", "operands": ["region", "in"]},
            {"operator": "EQ", "operands": ["exchange", "NSI"]},
        ],
    }
    assert nse_options == {"size": 10, "sortField": "dayvolume", "sortAsc": False}

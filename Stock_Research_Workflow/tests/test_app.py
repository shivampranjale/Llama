from pathlib import Path
from types import SimpleNamespace
from typing import Any

import streamlit as st
import yfinance as yf
from streamlit.testing.v1 import AppTest

import src.graph
import src.persistence
import src.tools.stock_search


def test_added_listing_is_submitted_when_running_research(
    monkeypatch: Any,
) -> None:
    calls: list[dict[str, Any]] = []
    screen_calls: list[tuple[object, dict[str, object]]] = []

    class FakeGraph:
        def __init__(self) -> None:
            self.values: dict[str, Any] = {}

        def invoke(
            self, state: dict[str, Any], *, config: dict[str, Any]
        ) -> dict[str, Any]:
            calls.append({**state, "config": config})
            self.values = {
                "status": "completed",
                "report": "# Research complete",
                "securities": [],
                "warnings": [],
                "token_usage": {},
                "trace": [],
                "sources": [],
                "messages": state["messages"],
            }
            return self.values

        def get_state(self, _: dict[str, Any]) -> SimpleNamespace:
            return SimpleNamespace(values=self.values)

    class FakeSessionStore:
        checkpointer = object()

        def __init__(self) -> None:
            self.session = src.persistence.ResearchSession(
                "test-session", "New session", "2025-01-01T00:00:00+00:00"
            )

        def list_sessions(
            self, _: str
        ) -> list[src.persistence.ResearchSession]:
            return [self.session]

        def get_or_create_user(self, username: str) -> src.persistence.ResearchUser:
            return src.persistence.ResearchUser(username.casefold(), username)

        def create_session(self, _: str) -> src.persistence.ResearchSession:
            return self.session

        def update_session(self, _: str, __: str, ___: str) -> None:
            return None

    def fake_screen(query: object, **kwargs: object) -> dict[str, object]:
        screen_calls.append((query, kwargs))
        return {"quotes": []}

    monkeypatch.setattr(
        src.graph,
        "create_research_graph",
        lambda _, *, checkpointer: FakeGraph(),
    )
    monkeypatch.setattr(
        src.persistence, "get_session_store", lambda: FakeSessionStore()
    )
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
    next(
        text_input for text_input in app.text_input if text_input.label == "Username"
    ).set_value("test-user")
    next(button for button in app.button if button.label == "Log in").click().run()
    assert not app.exception, app.exception
    assert screen_calls[0] == ("most_actives", {"count": 10})
    next(button for button in app.button if button.label == "Add listing").click().run()
    next(
        button for button in app.button if button.label == "Run research"
    ).click().run()

    assert not app.exception, app.exception
    assert len(calls) == 1
    assert calls[0]["identifiers"] == ["BBIT"]
    assert calls[0]["config"]["configurable"]["thread_id"] == "test-session"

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
    next(button for button in app.button if button.label == "Log out").click().run()
    assert not app.exception, app.exception
    assert any(text_input.label == "Username" for text_input in app.text_input)
    assert not any(button.label == "Run research" for button in app.button)

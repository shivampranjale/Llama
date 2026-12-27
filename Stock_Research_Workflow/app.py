"""Streamlit UI for the AI stock research and comparison agent."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.config import load_settings
from src.graph import create_research_graph
from src.persistence import get_session_store
from src.tools.market_overview import Market, fetch_market_overview
from src.tools.stock_search import search_securities
from src.ui import show_comparison, show_stock_analysis
from src.utils.errors import APP_ERRORS, PROVIDER_ERRORS
from src.utils.logging import configure_logging
from src.utils.pdf_export import render_report_pdf
from src.utils.research_inputs import research_identifiers

configure_logging()
st.set_page_config(page_title="AI Stock Research Agent", page_icon="📈", layout="wide")
st.markdown(
    """
    <style>
    main[data-testid="stMain"] {
        overflow: hidden;
    }

    main[data-testid="stMain"] > div[data-testid="stMainBlockContainer"] {
        box-sizing: border-box;
        flex: 1 1 0;
        height: 100%;
        min-height: 0;
        overflow: hidden;
        padding-bottom: 1.5rem;
    }

    div[data-testid="stMainBlockContainer"] > .stVerticalBlock {
        flex: 1 1 0;
        height: 100%;
        min-height: 0;
        overflow: hidden;
    }

    div[data-testid="stLayoutWrapper"]:has(.st-key-sticky-app-heading) {
        flex: 0 0 auto;
    }

    .st-key-sticky-app-heading {
        padding-top: 0;
    }

    div[data-testid="stMainBlockContainer"] > .stVerticalBlock > div[data-testid="stTabs"] {
        display: flex;
        flex: 1 1 0;
        flex-direction: column;
        height: 0;
        min-height: 0;
        overflow: hidden;
    }

    div[data-testid="stTabs"] > div {
        display: flex;
        flex: 1 1 0;
        flex-direction: column;
        min-height: 0;
        overflow: hidden;
    }

    div[data-testid="stTabs"] div[role="tablist"] {
        flex: 0 0 auto;
        background: var(--background-color);
    }

    div[data-testid="stTabs"] div[role="tabpanel"] {
        flex: 1 1 0;
        height: 0;
        min-height: 0;
        overflow-y: auto;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=600, show_spinner=False)
def _market_overview(market: Market) -> dict[str, Any]:
    return fetch_market_overview(market)


def _show_market_overview(
    market: Market,
    *,
    empty_message: str,
    source_label: str,
) -> None:
    try:
        overview_result = _market_overview(market)
    except PROVIDER_ERRORS as exc:
        st.warning(f"{source_label} unavailable: {exc}")
        return

    overview = overview_result["data"]
    if overview.empty:
        st.info(empty_message)
        return

    preferred = [
        column
        for column in (
            "symbol",
            "shortName",
            "longName",
            "currency",
            "regularMarketPrice",
            "regularMarketChangePercent",
            "regularMarketVolume",
        )
        if column in overview.columns
    ]
    st.dataframe(overview[preferred], width="stretch", hide_index=True)
    st.caption(
        f"Source: {source_label}; values may be delayed. "
        f"Retrieved {overview_result['retrieved_at']}."
    )


def _format_security(security: dict[str, Any]) -> str:
    return (
        f"{security['symbol']} — {security.get('name', 'N/A')} "
        f"({security.get('exchange', 'N/A')})"
    )


settings = load_settings()
session_store = get_session_store()
if not st.session_state.get("authenticated_username_key"):
    with st.container(key="sticky-app-heading"):
        st.title("AI Stock Research & Comparison Agent")
        st.caption("Sign in with a local username to access your saved sessions.")
    with st.form("username-login"):
        username_input = st.text_input("Username")
        st.caption(
            "Username-only sign-in identifies a local profile; it does not verify "
            "identity or protect data with a password."
        )
        login_submitted = st.form_submit_button("Log in")
    if login_submitted:
        try:
            user = session_store.get_or_create_user(username_input)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state["authenticated_username_key"] = user.username_key
            st.session_state["authenticated_username"] = user.username
            st.rerun()
    st.stop()

username_key = st.session_state["authenticated_username_key"]
username = st.session_state["authenticated_username"]
sessions = session_store.list_sessions(username_key)
if not sessions:
    sessions = [session_store.create_session(username_key)]
sessions_by_id = {session.session_id: session for session in sessions}
if st.session_state.get("active_session_id") not in sessions_by_id:
    st.session_state["active_session_id"] = sessions[0].session_id

research_graph = create_research_graph(
    settings, checkpointer=session_store.checkpointer
)

with st.container(key="sticky-app-heading"):
    st.title("AI Stock Research & Comparison Agent")
    st.caption(
        "Evidence-backed research for education. This application does not execute "
        "trades or provide personalized investment advice."
    )

with st.sidebar:
    st.caption(f"Signed in as **{username}**")
    if st.button("Log out", width="stretch"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    st.subheader("Research sessions")
    if st.button("New session", width="stretch"):
        new_session = session_store.create_session(username_key)
        st.session_state["active_session_id"] = new_session.session_id
        st.rerun()

    active_session_id = st.selectbox(
        "Saved sessions",
        options=list(sessions_by_id),
        format_func=lambda session_id: sessions_by_id[session_id].title,
        key="active_session_id",
    )
    thread_config = {"configurable": {"thread_id": active_session_id}}

    st.header("Research")
    search_query = st.text_input("Find a company or ticker", key="security_search")
    if st.button("Search securities", width="stretch"):
        try:
            st.session_state["search_candidates"] = search_securities(search_query)
            if not st.session_state["search_candidates"]:
                st.info("No matching listed equities or ETFs were found.")
        except PROVIDER_ERRORS as exc:
            st.error(f"Security search failed: {exc}")

    candidates = st.session_state.get("search_candidates", [])
    if candidates:
        candidate_by_label = {_format_security(item): item for item in candidates}
        selected_label = st.selectbox(
            "Select exchange listing",
            list(candidate_by_label),
            key="security_search_choice",
        )
        if st.button("Add listing", width="stretch"):
            symbol = candidate_by_label[selected_label]["symbol"]
            symbols = list(st.session_state.get("selected_symbols", []))
            if symbol not in symbols:
                symbols.append(symbol)
            if len(symbols) > 3:
                st.error("The workflow supports no more than three securities.")
            else:
                st.session_state["selected_symbols"] = symbols
                st.session_state["selected_symbol_picker"] = symbols

    st.session_state.setdefault(
        "selected_symbol_picker", st.session_state.get("selected_symbols", [])
    )
    selected_symbols = st.multiselect(
        "Selected securities (up to 3)",
        options=st.session_state.get("selected_symbols", []),
        key="selected_symbol_picker",
    )
    st.session_state["selected_symbols"] = selected_symbols
    identifiers_text = st.text_input(
        "Or enter comma-separated tickers/company names",
        placeholder="e.g. AAPL, MSFT",
    )
    question = st.text_area(
        "Research question",
        value=(
            "Summarize performance, fundamentals, technicals, recent developments, "
            "and key risks."
        ),
        height=110,
    )
    if st.button("Run research", type="primary", width="stretch"):
        identifiers = research_identifiers(identifiers_text, selected_symbols)
        with st.spinner("Resolving securities and gathering research evidence..."):
            try:
                research_graph.invoke(
                    {
                        "query": question,
                        "identifiers": identifiers,
                        "messages": [HumanMessage(content=question)],
                    },
                    config=thread_config,
                )
                session_store.update_session(
                    username_key, active_session_id, question
                )
                status = research_graph.get_state(thread_config).values.get("status")
                if status == "completed":
                    st.success(
                        f"Research completed for {', '.join(identifiers)}. "
                        "See the analysis and report tabs."
                    )
                else:
                    st.warning(
                        research_graph.get_state(thread_config).values.get(
                            "report", f"Research finished with status: {status or 'unknown'}."
                        )
                    )
            except APP_ERRORS as exc:
                st.error(f"Research workflow failed: {exc}")

thread_state = research_graph.get_state(thread_config).values
result = thread_state if thread_state.get("status") else None
dashboard_tab, analysis_tab, comparison_tab, report_tab, observability_tab = st.tabs(
    ["Dashboard", "Stock Analysis", "Comparison", "Research Report", "Observability"]
)

with dashboard_tab:
    with st.expander("Conversation history", expanded=False):
        messages = thread_state.get("messages", [])
        visible_messages = [
            message
            for message in messages
            if isinstance(message, HumanMessage)
            or (
                isinstance(message, AIMessage)
                and not getattr(message, "tool_calls", None)
            )
        ]
        if visible_messages:
            for message in visible_messages:
                role = "You" if isinstance(message, HumanMessage) else "Assistant"
                st.markdown(f"**{role}:** {message.content}")
        else:
            st.info("This session has no conversation yet.")

    market_selection = st.radio(
        "Equity market",
        ["US Equities", "NSE Equities"],
        horizontal=True,
        key="market_overview_selection",
    )
    if market_selection == "NSE Equities":
        st.subheader("Most active NSE equities")
        _show_market_overview(
            "nse",
            empty_message="Yahoo Finance returned no active NSE equities.",
            source_label="Yahoo Finance India-region, NSE-exchange screener",
        )
    else:
        st.subheader("Most active US equities")
        _show_market_overview(
            "us",
            empty_message="Yahoo Finance returned no active US equities.",
            source_label="Yahoo Finance US most-active screener",
        )
    st.info(
        "Use the sidebar to search securities and run a single-stock analysis or "
        "comparison of up to three listings."
    )

with analysis_tab:
    st.subheader("Stock analysis")
    if result:
        show_stock_analysis(result)
    else:
        st.info("Run research from the sidebar to populate this view.")

with comparison_tab:
    st.subheader("Multi-stock comparison")
    if result and result.get("comparison"):
        show_comparison(result)
    else:
        st.info("Select at least two securities to view a comparison.")

with report_tab:
    st.subheader("Research report")
    if result:
        st.markdown(result.get("report", "No report was generated."))
        report_text = result.get("report", "")
        if report_text:
            st.download_button(
                "Download PDF report",
                data=render_report_pdf("Stock Research Report", report_text),
                file_name="stock_research_report.pdf",
                mime="application/pdf",
            )
    else:
        st.info("Run research from the sidebar to create a report.")

with observability_tab:
    st.subheader("Execution observability")
    if not result:
        st.info("Run a workflow to inspect warnings, sources, and tool traces.")
    else:
        warnings = result.get("warnings", [])
        if warnings:
            st.warning("Data and workflow warnings")
            for warning in warnings:
                st.write(f"- {warning}")
        else:
            st.success("No workflow warnings were reported.")
        st.write("Status:", result.get("status", "N/A"))
        usage = result.get("token_usage", {})
        st.write("Token usage and estimated cost:")
        st.json(
            {
                "input_tokens": usage.get("input_tokens", "N/A"),
                "output_tokens": usage.get("output_tokens", "N/A"),
                "estimated_cost_usd": usage.get("estimated_cost_usd", "N/A"),
            }
        )
        st.write("Tool and node trace:")
        trace_frame = pd.DataFrame(result.get("trace", []))
        if not trace_frame.empty:
            st.dataframe(trace_frame, width="stretch", hide_index=True)
        st.write("Cited sources:")
        sources = result.get("sources", [])
        if sources:
            st.dataframe(pd.DataFrame(sources), width="stretch", hide_index=True)
        else:
            st.info("No source URLs were returned.")

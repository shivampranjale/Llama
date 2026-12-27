"""Reusable Streamlit renderers for analysis and comparisons."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st


def show_stock_analysis(state: dict[str, Any]) -> None:
    securities = state.get("securities", [])
    if not securities:
        st.info(state.get("report", "No securities were resolved."))
        return
    market_data = state.get("market_data", {})
    technicals = state.get("technicals", {})
    news = state.get("news", {})
    for security in securities:
        ticker = security["symbol"]
        data = market_data.get(ticker, {})
        fundamentals = data.get("fundamentals", {})
        st.markdown(f"### {security.get('name', ticker)} ({ticker})")
        st.caption(
            f"Exchange: {security.get('exchange', 'N/A')} · "
            f"Currency: {fundamentals.get('currency', 'N/A')} · "
            f"Retrieved: {data.get('retrieved_at', 'N/A')}"
        )
        st.markdown("#### Fundamentals")
        metric_rows = [
            {
                "Metric": key.replace("_", " ").title(),
                "Value": value if value is not None else "N/A",
            }
            for key, value in fundamentals.get("metrics", {}).items()
        ]
        st.dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True)
        st.markdown("#### Technical indicators")
        indicator_data = technicals.get(ticker, {}).get("metrics", {})
        indicator_rows = [
            {
                "Indicator": key.replace("_", " ").upper(),
                "Value": value if value is not None else "N/A",
            }
            for key, value in indicator_data.items()
        ]
        st.dataframe(pd.DataFrame(indicator_rows), width="stretch", hide_index=True)
        history = pd.DataFrame(data.get("history", []))
        if not history.empty:
            history["date"] = pd.to_datetime(history["date"])
            history = history.sort_values("date")
            history["SMA 20"] = history["close"].rolling(20, min_periods=20).mean()
            history["SMA 50"] = history["close"].rolling(50, min_periods=50).mean()
            st.plotly_chart(
                px.line(
                    history,
                    x="date",
                    y=["close", "SMA 20", "SMA 50"],
                    title=f"{ticker} adjusted daily close",
                ),
                width="stretch",
            )
        articles = news.get(ticker, [])
        if articles:
            st.markdown("#### Recent news")
            for article in articles:
                title = article.get("title") or "Untitled article"
                url = article.get("url")
                publisher = article.get("publisher", "N/A")
                published = article.get("published_at", "N/A")
                summary = article.get("summary") or ""
                if url:
                    st.markdown(f"- [{title}]({url}) — {publisher}, {published}")
                else:
                    st.write(f"- {title}")
                if summary:
                    st.caption(summary)


def show_comparison(state: dict[str, Any]) -> None:
    comparison = state["comparison"]
    performance = comparison.get("performance", {})
    if performance.get("dates") and performance.get("series"):
        frame = pd.DataFrame({"date": performance["dates"], **performance["series"]})
        st.plotly_chart(
            px.line(
                frame,
                x="date",
                y=list(performance["series"]),
                title="Normalized performance (common start = 100)",
                labels={
                    "value": "Normalized value",
                    "date": "Date",
                    "variable": "Ticker",
                },
            ),
            width="stretch",
        )
        st.caption(
            f"Shared comparison period: {performance.get('common_start')} to "
            f"{performance.get('common_end')}. Percentage movement is compared; "
            "share prices are not directly comparable and currencies are not converted."
        )
    for warning in performance.get("warnings", []):
        st.warning(warning)
    st.dataframe(
        pd.DataFrame(comparison.get("metrics", {})).T,
        width="stretch",
    )

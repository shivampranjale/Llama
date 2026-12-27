# AI Stock Research & Comparison Agent

A modular financial research application using Streamlit, LangGraph, yfinance,
Tavily, pandas, Plotly, and ReportLab. It supports company/ticker lookup, single-stock
research, comparison of up to three securities, source-backed reports, and PDF export.
It is for research and education only; it does not execute trades or provide
personalized investment advice.

## Features

- Search securities by company name or ticker and show exchange/currency details.
- Switch between most-active US and NSE equities from the Dashboard market selector.
- Retrieve fundamentals and price history with source and retrieval timestamps.
- Compute SMA(20/50/200), EMA(20), RSI(14), MACD, annualized historical volatility,
  52-week high/low, and one-year return deterministically.
- Compare up to three securities on normalized values with common comparison dates.
- Retrieve Yahoo Finance and Tavily news with source links.
- Generate an evidence-based report with separate AI interpretation.
- Keep independent research sessions and conversation memory in a local SQLite
  database using LangGraph's SQLite checkpointer.
- Inspect warnings, tool execution traces, citations, and available token/cost metadata.
- Download the research report as PDF.

## Architecture

See [docs/architecture.md](docs/architecture.md) and
[docs/design_decisions.md](docs/design_decisions.md). The LangGraph flow routes general
questions directly to the LLM and stock research through ticker resolution, bounded
market/news tool calls, deterministic analysis, comparison, report generation, and
validation.

## Installation

Python 3.10 or later is recommended.

```powershell
cd Stock_Research_Workflow
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The app loads credentials from `D:\lang_graph_assignment\.env`; keep the existing
`OPENAI_API_KEY` and optional `TAVILY_API_KEY` there. `.env.example` documents the
supported settings and is not a credentials file. The default model is
`gpt-5.6-luna`, matching the reference notebook; `OPENAI_MODEL` can override it.
The application can still retrieve Yahoo Finance data without either key; LLM
answers and interpretation require an OpenAI-compatible credential. Set
`OPENAI_BASE_URL` and `OPENAI_MODEL` for compatible deployments.
Research sessions and conversation history are stored locally in
`D:\lang_graph_assignment\portfolio-projects\Stock_Research_Workflow\.stock_research\sessions.sqlite`
by default. Set
`STOCK_RESEARCH_DB_PATH` to use a different SQLite file. Use the sidebar to create
and switch between saved sessions. The username prompt creates a local profile
key and scopes saved sessions by that key; there is no password, identity
verification, or access control, so this is not secure authentication.
Optional token price rates can be entered as `OPENAI_INPUT_USD_PER_1M` and
`OPENAI_OUTPUT_USD_PER_1M`; if absent, cost is shown as unavailable. For the
`gpt-5.6-luna` model, the configured rates are `$0.20` input and `$1.20` output
per 1 million tokens.

## Run

```powershell
streamlit run app.py
```

Enter a username and click **Log in** when the app opens. Click **Log out** in the
sidebar to return to the username prompt. Create or select a session in the sidebar,
then use the search panel to resolve a company name, enter one or more resolved
symbols (up to three), and ask a research question. Click **Run research** to collect
data and create a report. Follow-up general questions in that session can use its
saved conversation history. The comparison chart, citations, tool trace, and PDF
download are shown after completion. The dashboard also displays a market overview.

## Tests

```powershell
python -m pytest
```

Tests mock market and news providers and do not incur API costs.

## Limitations

- yfinance and web search are third-party sources; availability, coverage, and
  update frequency are not guaranteed.
- Fundamentals may be missing, and technical indicators need sufficient daily
  history.
- The normalized comparison chart compares percentage movement, not absolute share
  prices. Currencies are shown separately; values are not FX-converted.
- LLM interpretation may be incomplete. Verify source data independently.
- API usage cost is shown only when token usage and pricing rates are available.

## Screenshots and roadmap

Screenshots can be added after launching the Streamlit UI in the target environment.
Possible future work includes alternate market-data providers, FX-normalized
comparisons, and a deployment-ready authentication layer.

## Why LangGraph instead of a sequential chain?

LangGraph makes the routing and feedback loop explicit: general questions can exit
after one LLM response, while stock requests can call bounded research tools and
continue through deterministic analysis and validation. Its typed state and conditional
edges make tool traces, warnings, and error paths easier to inspect and test than a
single opaque sequential chain.

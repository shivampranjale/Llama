"""LangGraph workflow for stock research and general questions."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agents.researcher import build_research_report
from src.agents.router import route_query
from src.agents.validator import append_trace, validate_report
from src.analysis.comparison import compare_fundamentals, normalize_performance
from src.analysis.technical import calculate_technicals
from src.config import Settings, create_chat_model, load_settings
from src.state import ResearchState
from src.tools.market_data import collect_market_data
from src.tools.news_search import fetch_company_news
from src.tools.stock_search import AmbiguousSecurityError, resolve_security
from src.utils.errors import LLM_ERRORS, PROVIDER_ERRORS

logger = logging.getLogger(__name__)

GENERAL_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer general questions clearly. For financial "
    "questions, do not invent current market facts; explain that current stock data "
    "must be retrieved from the research workflow."
)


def create_research_graph(
    settings: Settings | None = None,
    *,
    llm: Any | None = None,
    security_resolver: Callable[[str], dict[str, Any]] = resolve_security,
    market_fetcher: Callable[[str], dict[str, Any]] = collect_market_data,
    news_fetcher: Callable[[str], dict[str, Any]] | None = None,
    checkpointer: Any | None = None,
) -> Any:
    """Create a compiled workflow with injectable provider functions for tests."""
    settings = settings or load_settings()
    model = llm if llm is not None else create_chat_model(settings)
    news_fetcher = news_fetcher or (
        lambda ticker: fetch_company_news(ticker, settings=settings)
    )

    @tool("fetch_market_data")
    def fetch_market_data_tool(ticker: str) -> str:
        """Fetch current quote, fundamentals, and one year of daily prices for a ticker."""
        try:
            result = market_fetcher(ticker)
            result.setdefault("ticker", ticker.upper())
            result.setdefault(
                "success", bool(result.get("history") or result.get("fundamentals"))
            )
            return json.dumps(result, default=str)
        except PROVIDER_ERRORS as exc:
            logger.warning("Market-data tool failed for %s: %s", ticker, exc)
            return json.dumps(
                {
                    "ticker": ticker.upper(),
                    "success": False,
                    "error": str(exc),
                    "warnings": [f"Market-data request failed for {ticker}: {exc}"],
                }
            )

    @tool("fetch_company_news")
    def fetch_company_news_tool(ticker: str) -> str:
        """Fetch source-linked company news for a ticker."""
        try:
            result = news_fetcher(ticker)
            result.setdefault("ticker", ticker.upper())
            result.setdefault("success", bool(result.get("articles")))
            return json.dumps(result, default=str)
        except PROVIDER_ERRORS as exc:
            logger.warning("News tool failed for %s: %s", ticker, exc)
            return json.dumps(
                {
                    "ticker": ticker.upper(),
                    "success": False,
                    "articles": [],
                    "error": str(exc),
                    "warnings": [f"News request failed for {ticker}: {exc}"],
                }
            )

    tools = [fetch_market_data_tool, fetch_company_news_tool]

    def router_node(state: ResearchState) -> dict[str, Any]:
        routing_state = {**state, "warnings": [], "trace": []}
        return {
            **route_query(routing_state),
            "securities": [],
            "market_data": {},
            "technicals": {},
            "news": {},
            "comparison": {},
            "report": "",
            "sources": [],
            "token_usage": {},
        }

    def route_by_intent(state: ResearchState) -> str:
        return state.get("intent", "general")

    def general_answer_node(state: ResearchState) -> dict[str, Any]:
        if model is None:
            answer = (
                "General LLM response is unavailable because OPENAI_API_KEY is not "
                "configured. Add the key to your environment or .env file."
            )
            success = False
            detail = "No OpenAI-compatible API key configured."
            usage: dict[str, Any] = {}
        else:
            try:
                response = model.invoke(
                    [SystemMessage(content=GENERAL_SYSTEM_PROMPT), *_conversation_history(state)]
                )
                answer = _message_text(response.content)
                usage = _token_usage(response, settings)
                success = True
                detail = "General question answered by the configured LLM."
            except LLM_ERRORS as exc:
                logger.exception("General-question LLM call failed.")
                answer = f"General LLM response failed: {exc}"
                usage = {}
                success = False
                detail = f"LLM request failed: {exc}"
        return {
            "report": answer,
            "messages": [AIMessage(content=answer)],
            "token_usage": usage,
            "status": "completed" if success else "llm_unavailable",
            "trace": append_trace(
                state.get("trace", []), "general_answer", success, detail
            ),
        }

    def ticker_resolver_node(state: ResearchState) -> dict[str, Any]:
        resolved: list[dict[str, Any]] = []
        warnings = list(state.get("warnings", []))
        trace = list(state.get("trace", []))
        for identifier in state.get("identifiers", []):
            try:
                security = security_resolver(identifier)
                if security["symbol"] not in {item["symbol"] for item in resolved}:
                    resolved.append(security)
                trace = append_trace(
                    trace,
                    "ticker_resolver",
                    True,
                    f"Resolved {identifier} to {security['symbol']} "
                    f"({security.get('exchange', 'exchange unavailable')}).",
                )
            except AmbiguousSecurityError as exc:
                warnings.append(str(exc))
                warnings.append(
                    "Choose a specific ticker/exchange from the search results and retry."
                )
                trace = append_trace(trace, "ticker_resolver", False, str(exc))
                return {
                    "securities": [],
                    "warnings": warnings,
                    "trace": trace,
                    "report": str(exc),
                    "messages": [AIMessage(content=str(exc))],
                    "status": "clarification_required",
                }
            except PROVIDER_ERRORS as exc:
                logger.warning("Ticker resolution failed for %s: %s", identifier, exc)
                warnings.append(f"Could not resolve '{identifier}': {exc}")
                trace = append_trace(
                    trace, "ticker_resolver", False, f"{identifier}: {exc}"
                )
        if len(resolved) > 3:
            warnings.append("Select no more than three unique securities.")
            resolved = []
        if not resolved:
            report = (
                "No securities could be resolved. Search for a company or ticker, "
                "select a listed security, and retry."
            )
            status = "resolution_failed"
        else:
            report = ""
            status = "ready"
        return {
            "securities": resolved,
            "warnings": warnings,
            "trace": trace,
            "report": report,
            "messages": [AIMessage(content=report)] if report else [],
            "status": status,
        }

    def route_after_resolution(state: ResearchState) -> str:
        return "ready" if state.get("securities") else "stop"

    def research_plan_node(state: ResearchState) -> dict[str, Any]:
        calls = []
        for security in state.get("securities", []):
            ticker = security["symbol"]
            for name in ("fetch_market_data", "fetch_company_news"):
                calls.append(
                    {
                        "name": name,
                        "args": {"ticker": ticker},
                        "id": uuid.uuid4().hex,
                        "type": "tool_call",
                    }
                )
        planned = AIMessage(content="", tool_calls=calls)
        trace = append_trace(
            state.get("trace", []),
            "research_planner",
            bool(calls),
            f"Planned {len(calls)} bounded provider calls for "
            f"{len(state.get('securities', []))} securities.",
        )
        return {"messages": [planned], "trace": trace}

    def aggregate_tools_node(state: ResearchState) -> dict[str, Any]:
        market_data: dict[str, dict[str, Any]] = {}
        news: dict[str, list[dict[str, Any]]] = {}
        warnings = list(state.get("warnings", []))
        trace = list(state.get("trace", []))
        for message in state.get("messages", []):
            if getattr(message, "type", None) != "tool":
                continue
            try:
                result = json.loads(message.content)
            except (TypeError, json.JSONDecodeError) as exc:
                detail = (
                    f"Could not parse {getattr(message, 'name', 'tool')} result: {exc}"
                )
                warnings.append(detail)
                trace = append_trace(
                    trace, getattr(message, "name", "tool"), False, detail
                )
                continue
            ticker = str(result.get("ticker", "")).upper()
            warnings.extend(result.get("warnings", []))
            tool_success = bool(result.get("success"))
            detail = result.get("error") or (
                "Provider returned research data."
                if tool_success
                else "Provider returned no usable data."
            )
            trace = append_trace(
                trace,
                getattr(message, "name", "tool"),
                tool_success,
                f"{ticker}: {detail}",
            )
            if message.name == "fetch_market_data":
                market_data[ticker] = result
            elif message.name == "fetch_company_news":
                news[ticker] = result.get("articles", [])
        return {
            "market_data": market_data,
            "news": news,
            "warnings": warnings,
            "trace": trace,
        }

    def technical_analyzer_node(state: ResearchState) -> dict[str, Any]:
        technicals: dict[str, dict[str, Any]] = {}
        warnings = list(state.get("warnings", []))
        for security in state.get("securities", []):
            ticker = security["symbol"]
            result = calculate_technicals(
                state.get("market_data", {}).get(ticker, {}).get("history", [])
            )
            technicals[ticker] = result
            warnings.extend(f"{ticker}: {warning}" for warning in result["warnings"])
        return {
            "technicals": technicals,
            "warnings": warnings,
            "trace": append_trace(
                state.get("trace", []),
                "technical_analyzer",
                True,
                "Calculated indicators from available daily close prices.",
            ),
        }

    def comparison_analyzer_node(state: ResearchState) -> dict[str, Any]:
        securities = state.get("securities", [])
        comparison = compare_fundamentals(
            securities,
            state.get("market_data", {}),
            state.get("technicals", {}),
        )
        comparison["performance"] = normalize_performance(
            securities, state.get("market_data", {})
        )
        warnings = list(state.get("warnings", []))
        warnings.extend(comparison["performance"].get("warnings", []))
        return {
            "comparison": comparison,
            "warnings": warnings,
            "trace": append_trace(
                state.get("trace", []),
                "comparison_analyzer",
                True,
                f"Compared {len(securities)} selected securities.",
            ),
        }

    def report_generator_node(state: ResearchState) -> dict[str, Any]:
        generated = build_research_report(
            query=state.get("query", ""),
            securities=state.get("securities", []),
            market_data=state.get("market_data", {}),
            technicals=state.get("technicals", {}),
            news=state.get("news", {}),
            comparison=state.get("comparison", {}),
            settings=settings,
            llm=model,
        )
        warnings = list(state.get("warnings", []))
        warnings.extend(generated["warnings"])
        return {
            "report": generated["report"],
            "sources": generated["sources"],
            "warnings": warnings,
            "token_usage": generated["token_usage"],
            "trace": append_trace(
                state.get("trace", []),
                "report_generator",
                True,
                "Assembled evidence report; AI interpretation status is shown in warnings.",
            ),
        }

    def report_validator_node(state: ResearchState) -> dict[str, Any]:
        report, warnings = validate_report(
            state.get("report", ""),
            state.get("sources", []),
            state.get("warnings", []),
        )
        return {
            "report": report,
            "messages": [AIMessage(content=report)],
            "warnings": warnings,
            "status": "completed",
            "trace": append_trace(
                state.get("trace", []),
                "report_validator",
                True,
                "Checked required report sections and source citation IDs.",
            ),
        }

    builder = StateGraph(ResearchState)
    builder.add_node("query_router", router_node)
    builder.add_node("general_answer", general_answer_node)
    builder.add_node("ticker_resolver", ticker_resolver_node)
    builder.add_node("research_plan", research_plan_node)
    builder.add_node("tools", ToolNode(tools=tools))
    builder.add_node("aggregate_tools", aggregate_tools_node)
    builder.add_node("technical_analyzer", technical_analyzer_node)
    builder.add_node("comparison_analyzer", comparison_analyzer_node)
    builder.add_node("report_generator", report_generator_node)
    builder.add_node("report_validator", report_validator_node)
    builder.add_conditional_edges(
        "query_router",
        route_by_intent,
        {"general": "general_answer", "research": "ticker_resolver", "invalid": END},
    )
    builder.add_edge("general_answer", END)
    builder.add_conditional_edges(
        "ticker_resolver",
        route_after_resolution,
        {"ready": "research_plan", "stop": END},
    )
    builder.add_conditional_edges(
        "research_plan",
        tools_condition,
        {"tools": "tools", END: END},
    )
    builder.add_edge("tools", "aggregate_tools")
    builder.add_edge("aggregate_tools", "technical_analyzer")
    builder.add_edge("technical_analyzer", "comparison_analyzer")
    builder.add_edge("comparison_analyzer", "report_generator")
    builder.add_edge("report_generator", "report_validator")
    builder.add_edge("report_validator", END)
    builder.set_entry_point("query_router")
    return builder.compile(checkpointer=checkpointer)


def _conversation_history(state: ResearchState) -> list[HumanMessage | AIMessage]:
    history = [
        message
        for message in state.get("messages", [])
        if isinstance(message, (HumanMessage, AIMessage))
        and not getattr(message, "tool_calls", None)
    ]
    query = state.get("query", "")
    if not history or not isinstance(history[-1], HumanMessage):
        history.append(HumanMessage(content=query))
    return history


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("text")
        )
    return str(content)


def _token_usage(response: Any, settings: Settings) -> dict[str, Any]:
    metadata = getattr(response, "response_metadata", {})
    usage = metadata.get("token_usage", {})
    input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
    output_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
    estimated_cost = None
    if (
        input_tokens is not None
        and output_tokens is not None
        and settings.input_usd_per_1m is not None
        and settings.output_usd_per_1m is not None
    ):
        estimated_cost = (
            input_tokens * settings.input_usd_per_1m
            + output_tokens * settings.output_usd_per_1m
        ) / 1_000_000
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": estimated_cost,
    }

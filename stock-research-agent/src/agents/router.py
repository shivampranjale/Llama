"""Intent routing for general questions and stock research."""

from __future__ import annotations

from typing import Any

from src.utils.citations import utc_now_iso


def route_query(state: dict[str, Any]) -> dict[str, Any]:
    identifiers = [
        str(value).strip()
        for value in state.get("identifiers", [])
        if str(value).strip()
    ]
    warnings = list(state.get("warnings", []))
    if len(identifiers) > 3:
        warnings.append("Select no more than three securities per research request.")
        return {
            "intent": "invalid",
            "status": "invalid",
            "warnings": warnings,
            "trace": _trace(
                state, "query_router", False, "More than three securities."
            ),
        }
    intent = "research" if identifiers else "general"
    return {
        "intent": intent,
        "status": "started",
        "trace": _trace(state, "query_router", True, f"Routed to {intent}."),
    }


def _trace(
    state: dict[str, Any],
    node: str,
    success: bool,
    detail: str,
) -> list[dict[str, Any]]:
    return [
        *state.get("trace", []),
        {
            "node": node,
            "success": success,
            "detail": detail,
            "timestamp": utc_now_iso(),
        },
    ]

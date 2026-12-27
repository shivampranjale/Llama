"""Citation and timestamp helpers for evidence-backed reports."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def source_record(
    source: str,
    retrieved_at: str,
    url: str,
    *,
    title: str | None = None,
) -> dict[str, str]:
    return {
        "source": source,
        "retrieved_at": retrieved_at,
        "url": url,
        "title": title or source,
    }


def as_float(value: Any) -> float | None:
    """Convert finite numeric provider values; represent invalid/missing data as None."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number

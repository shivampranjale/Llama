"""Helpers for turning the sidebar inputs into research identifiers."""

from __future__ import annotations


def research_identifiers(
    manual_entry: str,
    selected_symbols: list[str],
) -> list[str]:
    """Use manually entered identifiers when present, otherwise use selected listings."""
    entries = manual_entry.split(",") if manual_entry.strip() else selected_symbols
    identifiers: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        identifier = entry.strip()
        normalized = identifier.casefold()
        if identifier and normalized not in seen:
            identifiers.append(identifier)
            seen.add(normalized)
    return identifiers

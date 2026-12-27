"""Report checks for citations, required disclosures, and missing evidence."""

from __future__ import annotations

import re
from typing import Any

from src.utils.citations import utc_now_iso


def validate_report(
    report: str,
    sources: list[dict[str, str]],
    warnings: list[str],
) -> tuple[str, list[str]]:
    if not report.strip():
        raise ValueError("The report generator returned an empty report.")

    updated_warnings = list(warnings)
    source_ids = {source["id"] for source in sources}
    cited_ids = set(re.findall(r"\[(S\d+)\]", report))
    unsupported_ids = cited_ids - source_ids
    if unsupported_ids:
        updated_warnings.append(
            "Report contains citation IDs without a matching source: "
            + ", ".join(sorted(unsupported_ids))
        )
    if not sources:
        updated_warnings.append("Report has no verifiable source links.")
    interpretation_match = re.search(
        r"## AI interpretation\s*(.*?)\s*## Key risks",
        report,
        flags=re.DOTALL,
    )
    if interpretation_match:
        interpretation = interpretation_match.group(1).strip()
        interpretation_ids = set(re.findall(r"\[(S\d+)\]", interpretation))
        unavailable_interpretation = interpretation.startswith(
            (
                "AI interpretation was not generated",
                "AI interpretation could not be generated",
            )
        )
        if interpretation and not interpretation_ids and not unavailable_interpretation:
            updated_warnings.append(
                "AI interpretation has no in-text source citations and may contain unsupported claims."
            )
    for required in (
        "## Scope and observed facts",
        "## AI interpretation",
        "## Key risks",
    ):
        if required not in report:
            updated_warnings.append(
                f"Report is missing the required section: {required}."
            )
    return report, updated_warnings


def append_trace(
    trace: list[dict[str, Any]],
    node: str,
    success: bool,
    detail: str,
) -> list[dict[str, Any]]:
    return [
        *trace,
        {
            "node": node,
            "success": success,
            "detail": detail,
            "timestamp": utc_now_iso(),
        },
    ]

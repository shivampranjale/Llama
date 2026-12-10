from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Mapping, Sequence

LLM_INPUT_USD_PER_MILLION_TOKENS = 0.10
LLM_OUTPUT_USD_PER_MILLION_TOKENS = 0.50
EMBEDDING_USD_PER_MILLION_TOKENS = 0.02


@dataclass(frozen=True)
class CostEstimate:
    prompt_tokens: int
    completion_tokens: int
    embedding_tokens: int
    llm_input_usd: float
    llm_output_usd: float
    embedding_usd: float
    total_usd: float


def confidence_score(
    faithfulness_score: float | None,
    relevancy_score: float | None,
) -> float | None:
    """Return a simple mean of faithfulness and relevancy, not a calibrated probability."""
    if faithfulness_score is None or relevancy_score is None:
        return None

    scores = (float(faithfulness_score), float(relevancy_score))
    if any(not isfinite(score) or score < 0 or score > 1 for score in scores):
        raise ValueError("Faithfulness and relevancy scores must be between 0 and 1.")

    return sum(scores) / len(scores)


def estimate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    embedding_tokens: int,
) -> CostEstimate:
    token_counts = (prompt_tokens, completion_tokens, embedding_tokens)
    if any(not isinstance(count, int) or count < 0 for count in token_counts):
        raise ValueError("Token counts must be non-negative integers.")

    llm_input_usd = prompt_tokens * LLM_INPUT_USD_PER_MILLION_TOKENS / 1_000_000
    llm_output_usd = (
        completion_tokens * LLM_OUTPUT_USD_PER_MILLION_TOKENS / 1_000_000
    )
    embedding_usd = (
        embedding_tokens * EMBEDDING_USD_PER_MILLION_TOKENS / 1_000_000
    )
    return CostEstimate(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        embedding_tokens=embedding_tokens,
        llm_input_usd=llm_input_usd,
        llm_output_usd=llm_output_usd,
        embedding_usd=embedding_usd,
        total_usd=llm_input_usd + llm_output_usd + embedding_usd,
    )


def cost_estimate_dict(estimate: CostEstimate) -> dict[str, Any]:
    return asdict(estimate)


def route_query(query: str) -> str:
    """Route broad-summary intents separately from evidence-seeking questions."""
    summary_terms = (
        r"\bsummary\b",
        r"\bsummarize\b",
        r"\boverview\b",
        r"\bkey\s+topics?\b",
        r"\bmain\s+themes?\b",
        r"\bkeywords?\b",
    )
    if any(re.search(term, query, flags=re.IGNORECASE) for term in summary_terms):
        return "document_summary"
    return "document_evidence"


def build_hierarchy_rows(nodes: Sequence[Any]) -> list[dict[str, Any]]:
    nodes_by_id = {node.node_id: node for node in nodes}

    def get_depth(node_id: str, ancestry: frozenset[str] = frozenset()) -> int:
        if node_id in ancestry:
            raise ValueError("Chunk hierarchy contains a parent-child cycle.")
        node = nodes_by_id[node_id]
        parent = getattr(node, "parent_node", None)
        parent_id = getattr(parent, "node_id", None)
        if parent_id not in nodes_by_id:
            return 0
        return get_depth(parent_id, ancestry | {node_id}) + 1

    rows = []
    for node in nodes:
        parent = getattr(node, "parent_node", None)
        children = getattr(node, "child_nodes", None) or []
        metadata = node.metadata or {}
        rows.append(
            {
                "node_id": node.node_id,
                "parent_id": getattr(parent, "node_id", None),
                "child_ids": [
                    child.node_id for child in children if child.node_id in nodes_by_id
                ],
                "depth": get_depth(node.node_id),
                "file_name": metadata.get("file_name", "Unknown file"),
                "file_id": metadata.get("file_id"),
                "kind": "parent" if children else "leaf",
                "preview": " ".join(node.get_content().split())[:240],
            }
        )
    return rows


def evaluation_report_json(records: Sequence[Mapping[str, Any]]) -> str:
    return json.dumps(list(records), ensure_ascii=False, indent=2)


def evaluation_report_csv(records: Sequence[Mapping[str, Any]]) -> str:
    columns = (
        "timestamp",
        "query",
        "answer",
        "route",
        "retrieval_strategy",
        "confidence_score",
        "faithfulness_score",
        "relevancy_score",
        "correctness_score",
        "estimated_cost_usd",
        "citations",
        "feedback_rating",
        "feedback_comment",
    )
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for record in records:
        result = record.get("result", {})
        faithfulness = result.get("faithfulness") or {}
        relevancy = result.get("relevancy") or {}
        correctness = result.get("correctness") or {}
        cost = result.get("cost") or {}
        feedback = record.get("feedback") or {}
        writer.writerow(
            {
                "timestamp": record.get("timestamp"),
                "query": record.get("query"),
                "answer": result.get("answer"),
                "route": result.get("route"),
                "retrieval_strategy": result.get("retrieval_strategy"),
                "confidence_score": result.get("confidence_score"),
                "faithfulness_score": faithfulness.get("score"),
                "relevancy_score": relevancy.get("score"),
                "correctness_score": correctness.get("score"),
                "estimated_cost_usd": cost.get("total_usd"),
                "citations": json.dumps(
                    result.get("citations", []), ensure_ascii=False
                ),
                "feedback_rating": feedback.get("rating"),
                "feedback_comment": feedback.get("comment"),
            }
        )
    return output.getvalue()


def format_citations(source_nodes: Sequence[Any]) -> list[dict[str, Any]]:
    citations = []
    for number, source in enumerate(source_nodes, start=1):
        node = source.node
        metadata = node.metadata or {}
        file_name = metadata.get("file_name")
        if not file_name:
            file_name = Path(metadata.get("file_path", "Uploaded document")).name

        page = metadata.get("page_label") or metadata.get("page_number")
        label = f"{file_name}, p. {page}" if page else str(file_name)
        text = node.get_content().strip()
        score = source.score

        citations.append(
            {
                "number": number,
                "node_id": node.node_id,
                "label": label,
                "retrieval_score": float(score) if score is not None else None,
                "excerpt": " ".join(text.split())[:360],
            }
        )
    return citations

from __future__ import annotations

from typing import Any

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.query_engine import CitationQueryEngine

from .analytics import format_citations, route_query


class QueryRouterAgent:
    def route(self, query: str) -> str:
        return route_query(query)


class RetrievalAgent:
    def compare(
        self,
        query: str,
        standard_retriever: BaseRetriever,
        auto_merging_retriever: BaseRetriever,
    ) -> dict[str, list[dict[str, Any]]]:
        return {
            "standard": format_citations(standard_retriever.retrieve(query)),
            "auto_merging": format_citations(auto_merging_retriever.retrieve(query)),
        }


class AnswerGenerationAgent:
    def generate(self, query: str, query_engine: CitationQueryEngine) -> Any:
        return query_engine.query(query)


class AnswerReviewAgent:
    def review(
        self,
        query: str,
        response: Any,
        faithfulness_evaluator: Any,
        relevancy_evaluator: Any,
        correctness_evaluator: Any,
        reference_answer: str | None,
    ) -> dict[str, Any]:
        contexts = [source.node.get_content() for source in response.source_nodes]
        faithfulness = None
        relevancy = None
        if contexts:
            faithfulness = faithfulness_evaluator.evaluate_response(
                query=query,
                response=response,
            )
            relevancy = relevancy_evaluator.evaluate(
                query=query,
                response=response.response,
                contexts=contexts,
            )

        correctness = None
        if reference_answer and reference_answer.strip():
            correctness = correctness_evaluator.evaluate(
                query=query,
                response=response.response,
                reference=reference_answer.strip(),
            )
        return {
            "faithfulness": faithfulness,
            "relevancy": relevancy,
            "correctness": correctness,
        }

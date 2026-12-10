import csv
import json
import io
import unittest
from types import SimpleNamespace

from rag_app.analytics import (
    build_hierarchy_rows,
    confidence_score,
    estimate_cost,
    evaluation_report_csv,
    evaluation_report_json,
    format_citations,
    route_query,
)


class AnalyticsTests(unittest.TestCase):
    def test_confidence_averages_available_evaluator_scores(self):
        self.assertEqual(confidence_score(1.0, 0.0), 0.5)

    def test_confidence_is_unavailable_without_both_scores(self):
        self.assertIsNone(confidence_score(1.0, None))

    def test_confidence_rejects_out_of_range_scores(self):
        with self.assertRaises(ValueError):
            confidence_score(1.2, 0.5)

    def test_cost_estimate_includes_llm_and_embedding_usage(self):
        estimate = estimate_cost(1_000_000, 1_000_000, 1_000_000)
        self.assertAlmostEqual(estimate.total_usd, 0.62)

    def test_citations_include_file_page_and_excerpt(self):
        node = SimpleNamespace(
            node_id="chunk-1",
            metadata={"file_name": "paper.pdf", "page_label": "7"},
            get_content=lambda: "  supporting evidence\nfrom the source  ",
        )
        citation = SimpleNamespace(node=node, score=0.82)

        result = format_citations([citation])[0]

        self.assertEqual(result["label"], "paper.pdf, p. 7")
        self.assertEqual(result["node_id"], "chunk-1")
        self.assertEqual(result["excerpt"], "supporting evidence from the source")
        self.assertEqual(result["retrieval_score"], 0.82)

    def test_query_router_detects_summary_intent(self):
        self.assertEqual(route_query("Give me an overview of the report"), "document_summary")
        self.assertEqual(route_query("What caused the delay?"), "document_evidence")

    def test_hierarchy_rows_include_parent_child_depth_and_preview(self):
        parent = SimpleNamespace(
            node_id="parent",
            parent_node=None,
            child_nodes=[SimpleNamespace(node_id="leaf")],
            metadata={"file_name": "paper.pdf"},
            get_content=lambda: "parent context",
        )
        leaf = SimpleNamespace(
            node_id="leaf",
            parent_node=SimpleNamespace(node_id="parent"),
            child_nodes=[],
            metadata={"file_name": "paper.pdf"},
            get_content=lambda: "leaf evidence",
        )

        rows = build_hierarchy_rows([parent, leaf])

        self.assertEqual(rows[0]["kind"], "parent")
        self.assertEqual(rows[0]["child_ids"], ["leaf"])
        self.assertEqual(rows[1]["parent_id"], "parent")
        self.assertEqual(rows[1]["depth"], 1)

    def test_evaluation_report_exports_json_and_csv(self):
        records = [
            {
                "timestamp": "2026-12-10T00:00:00Z",
                "query": "What happened?",
                "result": {
                    "answer": "It happened.",
                    "route": "document_evidence",
                    "retrieval_strategy": "auto_merging",
                    "confidence_score": 0.9,
                    "faithfulness": {"score": 1.0},
                    "relevancy": {"score": 0.8},
                    "correctness": None,
                    "cost": {"total_usd": 0.001},
                    "citations": [{"label": "paper.pdf"}],
                },
                "feedback": {"rating": "Helpful", "comment": "Clear"},
            }
        ]

        json_report = json.loads(evaluation_report_json(records))
        csv_report = list(csv.DictReader(io.StringIO(evaluation_report_csv(records))))

        self.assertEqual(json_report[0]["query"], "What happened?")
        self.assertEqual(csv_report[0]["route"], "document_evidence")
        self.assertEqual(csv_report[0]["faithfulness_score"], "1.0")
        self.assertEqual(csv_report[0]["feedback_rating"], "Helpful")


if __name__ == "__main__":
    unittest.main()

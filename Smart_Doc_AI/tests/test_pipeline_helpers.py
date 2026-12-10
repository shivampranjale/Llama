import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chromadb
from llama_index.core.embeddings import MockEmbedding
from rag_app.pipeline import (
    RAGPipeline,
    _parse_summary_fields,
    _parse_uploads,
    _split_text,
)


class PipelineHelperTests(unittest.TestCase):
    def test_text_upload_records_parser_analytics(self):
        documents, analytics = _parse_uploads(
            [("notes.txt", b"\xef\xbb\xbfImportant note.")]
        )

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].metadata["file_id"], "0:notes.txt")
        self.assertEqual(analytics[0]["parser"], "Plain text")
        self.assertEqual(analytics[0]["characters"], len("Important note."))

    def test_summary_fields_require_all_sections(self):
        result = _parse_summary_fields(
            "Summary: A short overview.\nTopics: science; policy\nKeywords: data; risk",
            "notes.txt",
        )

        self.assertEqual(result["summary"], "A short overview.")
        self.assertEqual(result["topics"], ["science", "policy"])
        self.assertEqual(result["keywords"], ["data", "risk"])
        with self.assertRaises(ValueError):
            _parse_summary_fields("Summary: incomplete", "notes.txt")

    def test_long_document_summary_uses_map_reduce(self):
        class SummaryModel:
            def __init__(self):
                self.calls = 0

            def complete(self, prompt):
                self.calls += 1
                return SimpleNamespace(
                    text=(
                        "Summary: Concise section summary.\n"
                        "Topics: retrieval\n"
                        "Keywords: evidence"
                    )
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = RAGPipeline("validation-only", Path(temp_dir))
            summary_model = SummaryModel()
            pipeline.evaluation_llm = summary_model

            result = pipeline._summarize_document("long.txt", "x" * 12_001)

        self.assertEqual(summary_model.calls, 3)
        self.assertEqual(result["summary"], "Concise section summary.")

    def test_split_text_preserves_all_non_whitespace_content(self):
        text = ("alpha beta gamma delta " * 20).strip()

        parts = _split_text(text, 40)

        self.assertTrue(all(len(part) <= 40 for part in parts))
        self.assertEqual(" ".join(parts).split(), text.split())

    def test_feedback_is_saved_as_local_jsonl(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = RAGPipeline("validation-only", Path(temp_dir))
            pipeline.collection_name = "smartdoc_test"

            feedback = pipeline.record_feedback(
                record_id="record-1",
                query="What happened?",
                answer="The event occurred.",
                rating="Helpful",
                comment="Clear answer",
            )
            saved = json.loads(
                (Path(temp_dir) / "feedback.jsonl").read_text(encoding="utf-8")
            )

        self.assertEqual(feedback["rating"], "Helpful")
        self.assertEqual(feedback["comment"], "Clear answer")
        self.assertEqual(saved["record_id"], "record-1")

    def test_build_index_creates_summary_hierarchy_and_retrieval_comparison(self):
        class SummaryModel:
            def complete(self, prompt):
                return SimpleNamespace(
                    text=(
                        "Summary: A document about retrieval systems.\n"
                        "Topics: retrieval; indexing\n"
                        "Keywords: vectors; chunks"
                    )
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = RAGPipeline("validation-only", Path(temp_dir))
            pipeline.evaluation_llm = SummaryModel()
            pipeline.embedding_model = MockEmbedding(embed_dim=8)
            source_text = (
                "Retrieval systems index documents and find relevant chunks. " * 120
            )

            with patch(
                "rag_app.pipeline.chromadb.PersistentClient",
                return_value=chromadb.EphemeralClient(),
            ):
                index_info = pipeline.build_index(
                    [("guide.txt", source_text.encode("utf-8"))]
                )
                comparison = pipeline.compare_retrieval(
                    "How are relevant chunks found?"
                )

        self.assertEqual(index_info["uploaded_files"], 1)
        self.assertEqual(index_info["summaries"][0]["topics"], ["retrieval", "indexing"])
        self.assertGreater(index_info["hierarchical_chunks"], index_info["chunks"])
        self.assertEqual(index_info["summary_vectors"], 1)
        self.assertTrue(comparison["standard"])
        self.assertTrue(comparison["auto_merging"])

    def test_answer_routes_summary_intent_through_summary_engine(self):
        source_node = SimpleNamespace(
            node=SimpleNamespace(
                node_id="summary-1",
                metadata={"file_name": "guide.txt", "source_type": "document_summary"},
                get_content=lambda: "A summary of the guide.",
            ),
            score=0.9,
        )
        response = SimpleNamespace(
            response="The guide covers retrieval.",
            source_nodes=[source_node],
        )

        class QueryEngine:
            def query(self, query):
                return response

        class Evaluator:
            def evaluate_response(self, query, response):
                return SimpleNamespace(score=1.0, passing=True, feedback="Grounded")

            def evaluate(self, query, response, contexts):
                return SimpleNamespace(score=1.0, passing=True, feedback="Relevant")

        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = RAGPipeline("validation-only", Path(temp_dir))
            pipeline.query_engines = {
                "standard": QueryEngine(),
                "auto_merging": QueryEngine(),
            }
            pipeline.summary_query_engine = QueryEngine()
            pipeline.faithfulness_evaluator = Evaluator()
            pipeline.relevancy_evaluator = Evaluator()

            result = pipeline.answer(
                "Give me an overview of the guide",
                retrieval_strategy="standard",
            )

        self.assertEqual(result["route"], "document_summary")
        self.assertEqual(result["retrieval_strategy"], "document_summary")
        self.assertEqual(result["citations"][0]["label"], "guide.txt")
        self.assertEqual(
            [step["agent"] for step in result["workflow"]],
            [
                "Query Router Agent",
                "Retrieval Agent",
                "Answer Generation Agent",
                "Answer Review Agent",
            ],
        )


if __name__ == "__main__":
    unittest.main()

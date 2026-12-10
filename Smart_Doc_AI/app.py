from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAIError

from rag_app.analytics import evaluation_report_csv, evaluation_report_json
from rag_app.pipeline import RAGPipeline, SUPPORTED_EXTENSIONS

PROJECT_DIR = Path(__file__).resolve().parent
PERSIST_DIR = PROJECT_DIR / ".chroma_db"

load_dotenv(PROJECT_DIR / ".env", override=False)
load_dotenv(PROJECT_DIR.parent.parent / ".env", override=False)


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        st.warning("No source nodes were retrieved for this answer.")
        return
    for citation in citations:
        st.markdown(f"**[{citation['number']}] {citation['label']}**")
        if citation.get("retrieval_score") is not None:
            st.caption(
                f"Retrieval score: {citation['retrieval_score']:.3f}"
                + (
                    f" · Chunk: `{citation['node_id'][:12]}`"
                    if citation.get("node_id")
                    else ""
                )
            )
        if citation.get("excerpt"):
            st.write(f"> {citation['excerpt']}")


def _render_collection_analytics(index_info: dict[str, Any]) -> None:
    st.subheader("Collection analytics")
    index_cost = index_info["index_cost"]
    metrics = st.columns(5)
    metrics[0].metric("Uploaded files", index_info["uploaded_files"])
    metrics[1].metric("Parsed documents/pages", index_info["documents"])
    metrics[2].metric("Leaf chunks", index_info["chunks"])
    metrics[3].metric("Hierarchy nodes", index_info["hierarchical_chunks"])
    metrics[4].metric("Estimated indexing cost", f"${index_cost['total_usd']:.6f}")
    st.caption(
        "Indexing tokens — "
        f"LLM input: {index_cost['prompt_tokens']:,} · "
        f"LLM output: {index_cost['completion_tokens']:,} · "
        f"Embeddings: {index_cost['embedding_tokens']:,}"
    )

    st.markdown("**Parser analytics**")
    parser_columns = (
        "file_name",
        "parser",
        "chunking_strategy",
        "parsed_documents",
        "characters",
        "hierarchical_chunks",
        "leaf_chunks",
        "average_leaf_characters",
    )
    st.dataframe(
        [
            {column: file_info.get(column) for column in parser_columns}
            for file_info in index_info["parser_analytics"]
        ],
        hide_index=True,
        width="stretch",
    )

    st.markdown("**Document summary layer**")
    for summary in index_info["summaries"]:
        with st.expander(summary["file_name"]):
            st.write(summary["summary"])
            st.caption("Topics: " + ", ".join(summary["topics"]))
            st.caption("Keywords: " + ", ".join(summary["keywords"]))

    hierarchy = index_info["hierarchy"]
    if hierarchy:
        file_options = {
            entry["file_id"]: entry["file_name"]
            for entry in index_info["parser_analytics"]
            if entry["file_id"]
        }
        selected_file = st.selectbox(
            "View chunk hierarchy for",
            options=list(file_options),
            format_func=lambda file_id: file_options[file_id],
            key="hierarchy_file",
        )
        table = []
        for node in hierarchy:
            if node["file_id"] != selected_file:
                continue
            prefix = "  " * node["depth"] + ("└─ " if node["depth"] else "")
            table.append(
                {
                    "Chunk": f"{prefix}{node['kind']} · {node['node_id'][:12]}",
                    "Parent": node["parent_id"] or "—",
                    "Children": len(node["child_ids"]),
                    "Preview": node["preview"],
                }
            )
        st.markdown("**Chunk hierarchy**")
        st.dataframe(table, hide_index=True, width="stretch")


def _render_query_result(record: dict[str, Any], pipeline: RAGPipeline) -> None:
    result = record["result"]
    st.subheader("Answer")
    st.markdown(result["answer"])

    st.subheader("Evaluation")
    faithfulness = result["faithfulness"]
    relevancy = result["relevancy"]
    correctness = result["correctness"]
    confidence = result["confidence_score"]
    columns = st.columns(4)
    columns[0].metric(
        "Confidence heuristic",
        f"{confidence:.0%}" if confidence is not None else "N/A",
    )
    columns[1].metric(
        "Faithfulness",
        f"{faithfulness['score']:.0%}"
        if faithfulness and faithfulness["score"] is not None
        else "N/A",
    )
    columns[2].metric(
        "Relevancy",
        f"{relevancy['score']:.0%}"
        if relevancy and relevancy["score"] is not None
        else "N/A",
    )
    columns[3].metric(
        "Correctness",
        f"{correctness['score']:.1f} / 5"
        if correctness and correctness["score"] is not None
        else "Reference needed",
    )
    st.caption(
        "Confidence is the mean of faithfulness and relevancy scores, not a "
        "calibrated probability. Correctness requires a reference answer."
    )

    st.subheader("Citations")
    _render_citations(result["citations"])

    comparison = result["retrieval_comparison"]
    if comparison:
        st.subheader("Retrieval strategy comparison")
        standard_column, merged_column = st.columns(2)
        for column, key, label in (
            (standard_column, "standard", "Standard retrieval"),
            (merged_column, "auto_merging", "Auto-merging retrieval"),
        ):
            with column:
                st.markdown(f"**{label}** · {len(comparison[key])} chunks")
                _render_citations(comparison[key])

    with st.expander("Retrieval debug and agent workflow"):
        st.markdown(
            f"Route: **{result['route']}** · "
            f"Strategy: **{result['retrieval_strategy']}**"
        )
        st.markdown("**Retrieved and merged citation chunks**")
        _render_citations(result["retrieval_debug"])
        st.markdown("**Workflow stages**")
        st.dataframe(result["workflow"], hide_index=True, width="stretch")

    with st.expander("Cost analytics"):
        per_query, cumulative = st.columns(2)
        with per_query:
            st.markdown("**This answer and its evaluations**")
            st.write(f"LLM input: {result['cost']['prompt_tokens']:,} tokens")
            st.write(f"LLM output: {result['cost']['completion_tokens']:,} tokens")
            st.write(f"Embedding: {result['cost']['embedding_tokens']:,} tokens")
            st.metric("Estimated cost", f"${result['cost']['total_usd']:.6f}")
        with cumulative:
            st.markdown("**Since this index was built**")
            st.write(
                f"LLM input: {result['cumulative_cost']['prompt_tokens']:,} tokens"
            )
            st.write(
                "LLM output: "
                f"{result['cumulative_cost']['completion_tokens']:,} tokens"
            )
            st.write(
                "Embedding: "
                f"{result['cumulative_cost']['embedding_tokens']:,} tokens"
            )
            st.metric(
                "Estimated cumulative cost",
                f"${result['cumulative_cost']['total_usd']:.6f}",
            )
        st.caption(
            "Estimates use configured standard Luna and text-embedding-3-small "
            "rates. Cached-input discounts are not applied."
        )

    if record.get("feedback"):
        feedback = record["feedback"]
        st.success(f"Feedback saved locally: {feedback['rating']}.")
        if feedback.get("comment"):
            st.caption(feedback["comment"])
    else:
        with st.form(f"feedback-{record['record_id']}"):
            st.markdown("**Was this answer helpful?**")
            st.caption("Feedback is saved locally and is not sent to the model.")
            rating = st.radio(
                "Answer feedback",
                ("Helpful", "Not helpful"),
                horizontal=True,
                label_visibility="collapsed",
            )
            comment = st.text_area(
                "Optional comment",
                max_chars=2000,
                key=f"feedback-comment-{record['record_id']}",
            )
            feedback_submitted = st.form_submit_button("Save feedback")
        if feedback_submitted:
            try:
                record["feedback"] = pipeline.record_feedback(
                    record_id=record["record_id"],
                    query=record["query"],
                    answer=result["answer"],
                    rating=rating,
                    comment=comment,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                st.exception(exc)
            else:
                st.success("Feedback saved locally.")


st.set_page_config(page_title="Smart Doc AI", page_icon="📄", layout="wide")
st.title("Smart Doc AI")
st.caption(
    "Upload documents, inspect ingestion and retrieval, then evaluate cited answers "
    "with a transparent multi-stage workflow."
)

api_key = os.environ.get("OPENAI_API_KEY", "").strip()
if not api_key:
    st.error("Set OPENAI_API_KEY in a local .env file to use the app.")
    st.code("OPENAI_API_KEY=your-key", language="text")
    st.stop()

st.session_state.setdefault("query_history", [])
st.session_state.setdefault("latest_record_id", None)

with st.sidebar:
    st.header("1 · Upload and index")
    uploads = st.file_uploader(
        "Choose PDF, DOCX, Markdown, or text files",
        type=list(SUPPORTED_EXTENSIONS),
        accept_multiple_files=True,
    )
    build_clicked = st.button(
        "Build / refresh index",
        type="primary",
        disabled=not uploads,
        width="stretch",
    )
    st.caption(
        "Luna high generates document summaries during ingestion. This adds model "
        "calls and is included in indexing cost."
    )

if build_clicked and uploads:
    pipeline = RAGPipeline(api_key=api_key, persist_dir=PERSIST_DIR)
    payloads = [(uploaded.name, uploaded.getvalue()) for uploaded in uploads]
    with st.spinner("Parsing, summarizing, embedding, and indexing documents…"):
        try:
            index_info = pipeline.build_index(payloads)
        except (OpenAIError, ImportError, OSError, RuntimeError, ValueError) as exc:
            st.exception(exc)
        else:
            st.session_state["rag_pipeline"] = pipeline
            st.session_state["index_info"] = index_info
            st.session_state["query_history"] = []
            st.session_state["latest_record_id"] = None
            st.success(
                f"Indexed {index_info['documents']} parsed documents from "
                f"{index_info['uploaded_files']} files into "
                f"{index_info['vectors']} vectors."
            )

pipeline = st.session_state.get("rag_pipeline")
index_info = st.session_state.get("index_info")

if pipeline is None:
    st.info("Upload one or more files, then build the index to start asking questions.")
    st.stop()

if index_info:
    st.caption(
        f"Active collection: `{index_info['collection']}` · "
        f"{index_info['chunks']} leaf chunks · "
        f"{index_info['summary_vectors']} document summaries"
    )
    with st.expander("Collection analytics and chunk hierarchy"):
        _render_collection_analytics(index_info)

st.header("2 · Ask, route, and evaluate")
with st.form("query_form"):
    question = st.text_area(
        "Question",
        placeholder="Ask a question grounded in your uploaded documents.",
        height=100,
    )
    retrieval_strategy = st.selectbox(
        "Evidence retrieval strategy",
        options=("auto_merging", "standard"),
        format_func=lambda strategy: {
            "auto_merging": "Auto-merging",
            "standard": "Standard",
        }[strategy],
    )
    compare_strategies = st.checkbox(
        "Compare standard and auto-merging retrieval for this query",
        value=False,
    )
    reference_answer = st.text_area(
        "Reference answer (optional)",
        placeholder="Provide a trusted answer to enable correctness scoring.",
        height=80,
    )
    submitted = st.form_submit_button("Get answer", type="primary")

if submitted:
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        with st.spinner("Routing, retrieving, generating, and reviewing the answer…"):
            try:
                result = pipeline.answer(
                    question,
                    reference_answer=reference_answer or None,
                    retrieval_strategy=retrieval_strategy,
                    compare_retrieval=compare_strategies,
                )
            except (OpenAIError, RuntimeError, ValueError) as exc:
                st.exception(exc)
            else:
                record = {
                    "record_id": uuid.uuid4().hex,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "query": question,
                    "result": result,
                    "feedback": None,
                }
                st.session_state["query_history"].append(record)
                st.session_state["latest_record_id"] = record["record_id"]

latest_record_id = st.session_state.get("latest_record_id")
latest_record = next(
    (
        record
        for record in reversed(st.session_state["query_history"])
        if record["record_id"] == latest_record_id
    ),
    None,
)
if latest_record is not None:
    _render_query_result(latest_record, pipeline)

history = st.session_state["query_history"]
if history:
    with st.expander(f"Evaluation report export · {len(history)} answers"):
        st.download_button(
            "Download JSON report",
            data=evaluation_report_json(history),
            file_name="smart_doc_ai_evaluation_report.json",
            mime="application/json",
        )
        st.download_button(
            "Download CSV report",
            data=evaluation_report_csv(history),
            file_name="smart_doc_ai_evaluation_report.csv",
            mime="text/csv",
        )

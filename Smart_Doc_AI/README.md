# Smart Doc AI

Smart Doc AI is a local Streamlit application for document-grounded question answering. It is based on the workflow in `project.ipynb` and uses LlamaIndex, ChromaDB, and OpenAI models.

## Features

- Upload PDF, DOCX, Markdown, and TXT documents with parser routing.
- Parse PDFs page by page and retain page metadata for citations.
- Generate and index a per-file summary, topics, and keywords during ingestion.
- Create a three-level hierarchical index and store its parent nodes in the document store.
- Compare standard vector retrieval with auto-merging retrieval.
- Route summary/overview requests to a document-summary collection; route other queries to the source-document collection.
- Generate cited answers with GPT-6 Luna at low reasoning effort.
- Evaluate faithfulness and relevancy with GPT-6 Luna at high reasoning effort; optionally evaluate correctness against a reference answer.
- Inspect parser, chunk, collection, token, and estimated-cost analytics.
- View parent-child chunk relationships and retrieval scores.
- Save answer feedback locally and export the current session's evaluation report as JSON or CSV.

## Architecture

```text
Upload
  -> Parser router (PDF, DOCX, Markdown, TXT)
  -> Per-file summaries, topics, and keywords (Luna high)
  -> Hierarchical chunking (2048 / 512 / 128)
  -> OpenAI embeddings
  -> ChromaDB source and summary collections
  -> Query Router Agent
       -> Summary query: summary collection
       -> Evidence query: standard or auto-merging retriever
  -> Answer Generation Agent (Luna low)
  -> Citation Query Engine
  -> Answer Review Agent (Luna high)
       -> Faithfulness and relevancy
       -> Optional correctness against a reference
  -> Confidence heuristic, retrieval diagnostics, and cost analytics
```

The workflow is composed of dedicated router, retrieval, answer-generation, and review components. The query router uses transparent intent rules rather than an extra model call: requests containing terms such as *summary*, *summarize*, *overview*, *key topics*, *main themes*, or *keywords* use document summaries. Other queries use source-document evidence.

## Project layout

```text
Smart_Doc_AI/
├── app.py                       # Streamlit interface
├── rag_app/
│   ├── agents.py                # Router, retrieval, answer, and review roles
│   ├── analytics.py             # Scoring, costs, hierarchy, and report exports
│   └── pipeline.py              # Parsing, summaries, indexing, retrieval, evaluation
├── tests/
│   ├── test_analytics.py
│   └── test_pipeline_helpers.py
├── data/
│   └── .gitkeep                 # Uploaded documents are not committed
├── .env.example
├── .gitignore
├── project.ipynb                # Source notebook
├── project.txt                  # Code and Markdown export of the notebook
├── README.md
└── requirements.txt
```

## Requirements

- Windows
- Python 3.12
- An OpenAI API key with access to `gpt-6-luna` and `text-embedding-3-small`

The dependency file pins a compatible LlamaIndex 0.12.3 set and ChromaDB 1.5.9. Use the project virtual environment rather than the separate notebook environment to avoid mixing incompatible integrations.

## Setup on Windows

Open PowerShell in the `Smart_Doc_AI` directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set your key:

```text
OPENAI_API_KEY=your-key
```

The application checks the project `.env` first, then the workspace-level `.env` one directory above the repository to support the original notebook setup. Do not commit either file.

Start the app:

```powershell
streamlit run app.py
```

If VS Code reports `streamlit` as an unresolved import, select this interpreter for the project:

```text
.venv\Scripts\python.exe
```

## Using the application

### 1. Upload and index

Upload one or more supported files and select **Build / refresh index**. The app extracts text, creates hierarchical nodes, generates summaries, embeds the leaf chunks and summaries, and stores them in separate Chroma collections.

Indexing uses Luna high for summary generation and OpenAI embeddings. The indexing token and estimated-cost totals include these calls. Large documents are summarized in bounded sections and combined before the final per-file summary.

### 2. Inspect ingestion

Open **Collection analytics and chunk hierarchy** to review:

- Uploaded file count, parsed page/document count, total hierarchy nodes, and leaf chunks.
- Parser used for each file, chunking strategy, extracted character count, and per-file chunk counts.
- Per-file summaries, topics, and keywords.
- Parent-child chunk relationships, hierarchy depth, and text previews.
- Indexing token counts and estimated cost.

### 3. Ask a question

Enter a question and choose **Auto-merging** or **Standard** evidence retrieval. Enable the comparison option to retrieve and display results from both strategies side by side. Comparison performs additional retrieval/embedding work, which is included in query cost analytics.

Summary-intent queries are routed to the summary collection regardless of the selected evidence retrieval strategy. Other queries use the selected source-document retrieval strategy.

### 4. Review the answer

The result includes the answer, file/page citations where available, retrieved excerpts, retrieval scores, routing decision, workflow stages, and cost analytics. Enable the reference-answer field when you want a correctness evaluation.

### 5. Capture feedback and export

Feedback is optional and saved locally to `.chroma_db/feedback.jsonl`; it is not sent to the model. JSON and CSV downloads include the question, answer, route, retrieval strategy, citations, evaluation scores, estimated costs, and any submitted feedback for the current Streamlit session.

## Evaluation and confidence

- **Faithfulness** checks whether the response is supported by retrieved context.
- **Relevancy** checks whether the response addresses the query.
- **Correctness** is evaluated only when a reference answer is provided.
- **Confidence** is the arithmetic mean of faithfulness and relevancy scores. It is a heuristic, not a calibrated probability.

With the pinned LlamaIndex 0.12.3 evaluators, faithfulness and relevancy scores are binary. Treat the displayed confidence accordingly.

## Models and estimated costs

- Answer generation: `gpt-6-luna`, low reasoning effort.
- Summary generation and answer review: `gpt-6-luna`, high reasoning effort.
- Embeddings: `text-embedding-3-small`.

The app registers GPT-6 Luna's context metadata locally because the pinned LlamaIndex integration predates the model. The configured standard rates in `rag_app/analytics.py` are estimates; cached-input discounts are not applied. Verify current provider pricing before using the displayed amounts for billing decisions.

Indexing summaries, embeddings, optional retrieval comparisons, and evaluation calls all contribute to API usage. No live API call is made by the unit tests.

## Local data and privacy

- Chroma collections and feedback are stored under `.chroma_db/`.
- The original `chroma_db/` folder is also ignored; the app writes to `.chroma_db/`.
- Uploaded source files under `data/` are excluded from Git (only `.gitkeep` is retained).
- `.env`, virtual environments, caches, and local Chroma data are excluded by `.gitignore`.
- Uploaded document text is sent to OpenAI for summary generation, embedding, answer generation, and evaluation. Do not upload documents unless that processing is acceptable for your data.
- Feedback is written to the local JSONL file and is not included in model prompts.

Rebuilding the same upload set replaces only its fingerprint-matched source and summary collections.

## Troubleshooting

### `ModuleNotFoundError: streamlit`

Activate `.venv` and install the project requirements:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Confirm VS Code is using `.venv\Scripts\python.exe`.

### Unknown model or Luna model metadata error

Run the app with the pinned project requirements. `pipeline.py` registers `gpt-6-luna` with LlamaIndex 0.12.3. Confirm that your API account has access to the requested model.

### Empty citations or no extractable text

Check that the uploaded file is a supported type and contains extractable text. Scanned/image-only PDFs may require OCR before ingestion.

### API or cost issues

Confirm the API key and model access. Indexing summaries and high-effort evaluations make additional model calls; leave the reference-answer field empty to skip correctness evaluation, and leave the comparison option unchecked to avoid extra retrieval work.

## Tests

Run the offline test suite from this directory:

```powershell
python -m unittest discover -s tests -v
```

The tests cover scoring, citation formatting, report exports, routing, summary parsing, parser analytics, feedback storage, and a local Chroma hierarchy/retrieval workflow with mock embeddings. They do not call the OpenAI API.
